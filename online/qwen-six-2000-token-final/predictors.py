"""Text predictions used as inputs to the DQN."""

from dataclasses import replace

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

FOLD_SEED = 1601

def fit_predictor(train, targets, indices):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True
    )
    features = vectorizer.fit_transform(train[i]["question"] for i in indices)
    models = []
    for action in range(len(targets[0])):
        labels = [targets[i][action] for i in indices]
        if len(set(labels)) == 1:
            models.append(float(labels[0]))
        else:
            models.append(LogisticRegression(C=1.0, random_state=0, max_iter=300).fit(features, labels))
    return {"vectorizer": vectorizer, "models": models}

def predict_from_model(predictor, queries):
    features = predictor["vectorizer"].transform(q["question"] for q in queries)
    probabilities = [
        [model] * len(queries) if isinstance(model, float) else model.predict_proba(features)[:, 1].tolist()
        for model in predictor["models"]
    ]
    return list(zip(*probabilities))

def predict(train, targets, indices, queries):
    return predict_from_model(fit_predictor(train, targets, indices), queries)


def predict_probabilities(train, validation, out=None):
    """Produce out-of-fold training estimates and training-only validation estimates."""
    questions = [row.question for row in train]
    targets = [row.rewards for row in train]
    oof = [None] * len(train)
    folds = KFold(n_splits=3, shuffle=True, random_state=FOLD_SEED)
    for fitted, held_out in folds.split(questions):
        estimates = predict(questions, targets, fitted, [questions[i] for i in held_out])
        for index, estimate in zip(held_out, estimates, strict=True):
            oof[index] = estimate
    if any(row is None for row in oof):
        raise ValueError("Missing out-of-fold estimate.")
    predictor = fit_predictor(questions, targets, range(len(train)))
    validation_probs = predict_from_model(predictor, [row.question for row in validation])
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_suffix(out.suffix + ".tmp")
        joblib.dump(predictor, temporary)
        temporary.replace(out)
    return oof, validation_probs


def with_predictions(rows, probabilities):
    return [replace(row, probabilities=tuple(prediction))
            for row, prediction in zip(rows, probabilities, strict=True)]
