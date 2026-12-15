"""Train-only text, subject, and cost estimates for Qwen2.5 routing."""

from itertools import pairwise
import re
from statistics import mean

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predictors import FOLD_SEED, predict_from_model, predict_probabilities, with_predictions


def public_features(records):
    result = []
    for record in records:
        text = record["question"]
        result.append({
            "subject": record["category"], "options": record["options"],
            "bytes": len(text.encode("utf-8")), "words": len(text.split()),
            "word_digit_punctuation_units": len(re.findall(r"[A-Za-z]+|\d{1,3}|[^\w\s]|[^\x00-\x7f]", text)),
            "newlines": text.count("\n"),
        })
    return result


def fit_context(rows, records, inputs):
    rewards = np.asarray([row.rewards for row in rows])
    global_mean = rewards.mean(axis=0)
    subjects = sorted({record["category"] for record in records})
    categories = {}
    for subject in subjects:
        selected = rewards[[record["category"] == subject for record in records]]
        categories[subject] = (selected.sum(axis=0) + 32 * global_mean) / (len(selected) + 32)
    model_order = list(records[0]["responses"])
    usable = [i for i, r in enumerate(records)
              if all(r["responses"][model]["usage"] is not None for model in model_order)]
    predictor = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), Ridge(alpha=10))
    predictor.fit([inputs[i] for i in usable], [rows[i].fees for i in usable])
    return dict(cost_predictor=predictor, categories=categories, global_mean=global_mean)


def expanded_features(rows, records, probabilities, context, reference, category_weight):
    subjects = [r["category"] for r in records]
    costs = context["cost_predictor"].predict(public_features(records))
    prior = [context["categories"].get(subject, context["global_mean"]) for subject in subjects]
    blended = (1 - category_weight) * np.asarray(probabilities) + category_weight * np.asarray(prior)
    cutoffs = np.asarray([row.upper_costs for row in rows])
    normalized_cost = np.clip(costs, 0, cutoffs) / reference
    return np.column_stack((blended, normalized_cost))


def prepare(train, val, training, validation, reference, out):
    text_file = out / "text.joblib"
    train_p, val_p = predict_probabilities(train, val, out=text_file)
    train_x = public_features(training)
    fold = KFold(n_splits=3, shuffle=True, random_state=FOLD_SEED)
    oof = {name: np.empty((len(train), 2 * len(train[0].fees)))
           for name in ("cost", "category_cost")}
    weights = {"cost": 0.0, "category_cost": 0.55}
    for fit, held in fold.split(train):
        context = fit_context([train[i] for i in fit], [training[i] for i in fit], [train_x[i] for i in fit])
        for name, weight in weights.items():
            oof[name][held] = expanded_features(
                [train[i] for i in held], [training[i] for i in held], [train_p[i] for i in held],
                context, reference, weight,
            )
    context = fit_context(train, training, train_x)
    context_file = out / "context.joblib"
    joblib.dump(dict(context, text=joblib.load(text_file), category_weights=weights), context_file)
    ready = {"text": (with_predictions(train, train_p), with_predictions(val, val_p), text_file)}
    for name, weight in weights.items():
        val_features = expanded_features(val, validation, val_p, context, reference, weight)
        ready[name] = (with_predictions(train, oof[name]), with_predictions(val, val_features), context_file)
    return ready


def transform(name, rows, records, predictor, reference):
    text = predictor if name == "text" else predictor["text"]
    probabilities = predict_from_model(text, [row.question for row in rows])
    if name != "text":
        probabilities = expanded_features(
            rows, records, probabilities, predictor, reference, predictor["category_weights"][name],
        )
    return with_predictions(rows, probabilities)


def potential_lines(rows, reference):
    """Upper concave envelope of fixed-policy mean rewards vs mean costs."""
    points = [(0.0, 0.0)]
    points.extend(sorted(
        (mean(row.fees[i] for row in rows) / reference, mean(row.rewards[i] for row in rows))
        for i in range(len(rows[0].fees))
    ))
    hull = []
    for point in points:
        if hull and point[1] <= hull[-1][1]:
            continue
        while len(hull) >= 2:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            x2, y2 = point
            if (y1 - y0) * (x2 - x1) > (y2 - y1) * (x1 - x0):
                break
            hull.pop()
        hull.append(point)
    lines = []
    for (x0, y0), (x1, y1) in pairwise(hull):
        slope = (y1 - y0) / (x1 - x0)
        lines.append([slope, y0 - slope * x0])
    lines.append([0.0, hull[-1][1]])
    return lines
