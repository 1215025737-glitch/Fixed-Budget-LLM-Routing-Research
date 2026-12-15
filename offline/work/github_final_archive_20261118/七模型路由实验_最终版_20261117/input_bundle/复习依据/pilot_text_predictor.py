"""Train-only, three-fold OOF pilot. No validation/test records or DQN training."""
import argparse
import csv
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_config(cfg):
    if cfg['status'] != 'PROPOSED_EXTENSION_V1_NOT_FINAL_APPROVAL':
        raise ValueError('Unknown extension proposal status.')
    if len(cfg['models']) != 7 or len(set(cfg['models'])) != 7:
        raise ValueError('Exactly seven ordered model names are required.')
    if cfg['costs'] != [1, 1.5, 3, 4, 4, 5, 50]:
        raise ValueError('This extension keeps the original simulation costs.')
    if cfg['predictor']['folds'] != 3:
        raise ValueError('This pilot is defined for three folds.')


def load_training(path, cfg):
    if digest(path) != cfg['source']['train_sha256']:
        raise ValueError('Training data hash mismatch. Do not replace data/splits.')
    records = [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if len(records) != cfg['source']['train_rows']:
        raise ValueError('Unexpected training row count.')
    ids, texts = set(), set()
    for row in records:
        sid = str(row['sample_id'])
        text = row['question']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Every question needs nonempty text.')
        group = ' '.join(text.split())
        if sid in ids or group in texts:
            raise ValueError('Duplicate ID or whitespace-normalized text. Use grouped folds instead.')
        ids.add(sid)
        texts.add(group)
        if any(type(row['scores'][m]) not in (int, float) or row['scores'][m] not in (0, 1)
               for m in cfg['models']):
            raise ValueError('Expected binary training labels for all seven models.')
    return records


def validate_prediction(row, expected_models=7):
    import math
    if set(row) != {'sample_id', 'predicted_scores'} or not isinstance(row['sample_id'], str):
        raise ValueError('Prediction records contain only ID and predicted_scores.')
    values = row['predicted_scores']
    if len(values) != expected_models or any(type(p) not in (int, float) or
                                            not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError('Seven finite [0,1] probability estimates are required.')


def make_vectorizer(cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    settings = cfg['predictor']['tfidf']
    return TfidfVectorizer(ngram_range=tuple(settings['ngram_range']),
                           min_df=settings['min_df'], max_features=settings['max_features'],
                           sublinear_tf=True, lowercase=True)


def positive_probabilities(x_fit, labels, x_eval, cfg):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(labels)) < 2:
        return np.full(x_eval.shape[0], float(labels.mean()))
    clf = LogisticRegression(C=cfg['predictor']['C'], max_iter=cfg['predictor']['max_iter'],
                             solver='liblinear', random_state=cfg['predictor']['fold_seed'])
    clf.fit(x_fit, labels)
    return clf.predict_proba(x_eval)[:, list(clf.classes_).index(1)]


def fit_oof(records, cfg, verbose=True):
    import numpy as np
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    texts = [r['question'] for r in records]
    labels = np.asarray([[r['scores'][m] for m in cfg['models']] for r in records], dtype=int)
    lengths = np.asarray([len(t) for t in texts], dtype=float).reshape(-1, 1)
    predictions = {key: np.full(labels.shape, np.nan) for key in ['text', 'length', 'prior']}
    fold_index = np.full(len(records), -1, dtype=int)
    folds = []
    for fold, (train_idx, eval_idx) in enumerate(KFold(n_splits=cfg['predictor']['folds'],
                                                     shuffle=True, random_state=cfg['predictor']['fold_seed']).split(texts)):
        assert not set(train_idx).intersection(eval_idx)
        vectorizer = make_vectorizer(cfg)
        x_fit = vectorizer.fit_transform([texts[i] for i in train_idx])
        x_eval = vectorizer.transform([texts[i] for i in eval_idx])
        scaler = StandardScaler()
        len_fit = scaler.fit_transform(lengths[train_idx])
        len_eval = scaler.transform(lengths[eval_idx])
        for action in range(len(cfg['models'])):
            y = labels[train_idx, action]
            predictions['prior'][eval_idx, action] = float(y.mean())
            predictions['text'][eval_idx, action] = positive_probabilities(x_fit, y, x_eval, cfg)
            predictions['length'][eval_idx, action] = positive_probabilities(len_fit, y, len_eval, cfg)
        fold_index[eval_idx] = fold
        folds.append({'fold': fold,
                      'fit_sample_ids': [str(records[i]['sample_id']) for i in train_idx],
                      'held_out_sample_ids': [str(records[i]['sample_id']) for i in eval_idx],
                      'vocabulary_size': len(vectorizer.vocabulary_)})
        if verbose:
            print(f'Fold {fold+1}/3 complete: fit {len(train_idx)}, held out {len(eval_idx)}; '
                  f'vocabulary {len(vectorizer.vocabulary_)}', flush=True)
    assert (fold_index >= 0).all()
    for pred in predictions.values():
        assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
    return labels, predictions, folds, fold_index


def score_predictions(labels, predictions, cfg):
    import numpy as np
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    metrics = []
    for action, model in enumerate(cfg['models']):
        y = labels[:, action]
        row = {'action': action, 'model': model, 'n': len(y), 'positive_rate': float(y.mean())}
        for name, matrix in predictions.items():
            p = matrix[:, action]
            row[name + '_brier'] = float(brier_score_loss(y, p))
            row[name + '_log_loss'] = float(log_loss(y, np.clip(p, 1e-12, 1-1e-12), labels=[0, 1]))
            row[name + '_auc'] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
        row['brier_improvement_over_prior'] = row['prior_brier'] - row['text_brier']
        row['brier_improvement_over_length'] = row['length_brier'] - row['text_brier']
        metrics.append(row)
    return metrics


def write_outputs(output, records, cfg, predictions, folds, fold_index, metrics, source_hash, elapsed):
    import sklearn
    import numpy as np
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prediction_path = output / 'train_oof_predictions.jsonl'
    with prediction_path.open('x', encoding='utf-8', newline='\n') as handle:
        for i, record in enumerate(records):
            row = {'sample_id': str(record['sample_id']), 'predicted_scores': predictions['text'][i].tolist()}
            validate_prediction(row)
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    (output/'folds.json').write_text(json.dumps({'folds': folds}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (output/'metrics.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    (output/'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    improvements = [m['brier_improvement_over_prior'] for m in metrics]
    summary = {'scope': 'training_internal_3fold_oof_pilot', 'n': len(records),
               'models_improving_brier_over_prior': sum(v > 0 for v in improvements),
               'macro_brier_improvement_over_prior': float(np.mean(improvements)),
               'macro_brier_improvement_over_length': float(np.mean([m['brier_improvement_over_length'] for m in metrics])),
               'interpretation': 'Descriptive predictor diagnostics only; no routing benefit or DQN improvement proven.',
               'gate': 'Discuss prediction and routing evidence jointly; no automatic pass threshold or win guarantee.',
               'training_oof_is_not_fully_label_independent_for_downstream_meta_evaluation': True,
               'limits': ['Repeatedly tuning on OOF metrics makes this an exploratory development diagnostic.',
                          'Probability estimates are not assumed calibrated.',
                          'Relative model advantages, budget feasibility and downstream routing must be evaluated separately.',
                          'No validation/test data or labels loaded; no DQN training or final evaluation performed.']}
    (output/'pilot_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    manifest = {'status': 'PILOT_NOT_FROZEN_FOR_FINAL_TRAINING', 'split': 'train',
                'feature_version': cfg['predictor_feature_version'], 'models': cfg['models'], 'row_count': len(records),
                'prediction_source': 'out_of_fold', 'fold_count': 3, 'fold_seed': cfg['predictor']['fold_seed'],
                'source_train_sha256': source_hash, 'extension_config_sha256': digest(ROOT/'extension_config.proposed.json'),
                'script_sha256': digest(__file__), 'prediction_sha256': digest(prediction_path),
                'folds_sha256': digest(output/'folds.json'), 'python_version': platform.python_version(),
                'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__, 'elapsed_seconds': elapsed,
                'input_fields': ['question'], 'target_fields': ['scores[ordered_model]'],
                'agent_input_excludes': ['scores', 'recorded_costs', 'sample_id', 'task', 'fold_id'],
                'full_train_predictor_saved': False, 'validation_read': False, 'test_read': False,
                'final_test_approval': False}
    (output/'prediction_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    body = ''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in [
        str(m['action']),m['model'],f"{m['prior_brier']:.5f}",f"{m['length_brier']:.5f}",
        f"{m['text_brier']:.5f}",f"{m['brier_improvement_over_prior']:+.5f}",
        '—' if m['text_auc'] is None else f"{m['text_auc']:.4f}"] )+'</tr>' for m in metrics)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A的训练集文本预测试验</title><style>body{font-family:"Microsoft YaHei",sans-serif;max-width:1150px;margin:35px auto;padding:0 20px;line-height:1.8;color:#20334b}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #d4dee9;text-align:left}th{background:#eef4fa}.note{padding:16px;background:#fff3d9}.scroll{overflow:auto}code{background:#eef3f7}</style>
<h1>A：训练集内部文本预测试验</h1><p class="note">本页仅分析训练集内部三折预测，未使用验证集或测试集。不能据此宣布路由得分提升，也不是最终实验成绩。</p>
<p>Brier为预测概率与0/1标签之间的均方误差，越低越好；改善值＝训练均分基准Brier−文本预测Brier，正数表示文本较好。长度预测器也使用相同的训练/留出折。</p>
<div class="scroll"><table><tr><th>动作</th><th>模型</th><th>均分基准Brier</th><th>长度Brier</th><th>文本Brier</th><th>较均分改善</th><th>文本AUC</th></tr>'''+body+'''</table></div>
<h2>接下来怎么判断</h2><ol><li>先看七个模型中哪些改善、哪些变差，再看平均改善；不要求七个全部改善。</li><li>若文本不如长度或恒定均分，先检查预测器，不直接投入大量DQN训练。</li><li>若出现可用信号，下一步评价预测预算规则。预测更准确不必然带来更好路由。</li></ol>
<p>把 <code>pilot_summary.json</code>、<code>metrics.csv</code> 和本页发回讨论。OOF文件可交给B联调，但状态仍为PILOT；本程序没有保存全训练集预测器，也未生成验证/测试预测。</p></html>'''
    (output/'pilot_report.html').write_text(page, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Check training data and installed libraries; do not fit models.')
    parser.add_argument('--output', type=Path, help='NEW output folder. Defaults to results/pilot_v1 in this package.')
    args = parser.parse_args(argv)
    try:
        cfg = read_json(ROOT/'extension_config.proposed.json')
        validate_config(cfg)
        train_path = ROOT/'data/train.jsonl'
        records = load_training(train_path, cfg)
        if importlib.util.find_spec('sklearn') is None:
            raise ValueError('scikit-learn is missing. Use the tested Anaconda base environment; see 03_A_first_steps_CMD.txt.')
        if args.check_only:
            print(f'CHECK PASSED: {len(records)} training rows, 7 models; training SHA-256 matches.')
            print('scikit-learn is available. No fitting, no validation/test data read, no files changed.')
            return 0
        output = args.output or ROOT/'results/pilot_v1'
        if output.exists():
            raise ValueError('Output exists; use a NEW --output such as results/pilot_v2. Do not overwrite old results.')
        start = time.perf_counter()
        labels, predictions, folds, fold_index = fit_oof(records, cfg)
        metrics = score_predictions(labels, predictions, cfg)
        write_outputs(output, records, cfg, predictions, folds, fold_index, metrics,
                      digest(train_path), time.perf_counter()-start)
        print('PILOT COMPLETE:', output.resolve())
        print('Open:', (output/'pilot_report.html').resolve())
        print('This is train-only exploration, not evidence that DQN or routing improved.')
        return 0
    except (ValueError, KeyError, OSError, ImportError) as exc:
        print('ERROR:',str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
