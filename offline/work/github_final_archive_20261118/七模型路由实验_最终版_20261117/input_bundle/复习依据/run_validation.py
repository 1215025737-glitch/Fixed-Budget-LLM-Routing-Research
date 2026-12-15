"""Full-train predictors and validation-only budget rules. No DQN or test data."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'reference_impl'))
sys.path.insert(0, str(ROOT/'code'))
from src.multi_model_env import MultiModelBudgetEnv, make_policy_info
from src.baselines_multi import StaticMixturePolicy
from predicted_policy_reference import PredictedReserveRule
from pilot_text_predictor import (load_training, make_vectorizer, read_json,
                                  validate_config, validate_prediction)

FAMILIES = ('prior', 'length', 'text')
SEED_STRIDE = 1_000_003


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False)+'\n', encoding='utf-8')


def dump_lines(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def dump_csv(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_validation(records, training, cfg, manifest):
    if len(records) != 2008:
        raise ValueError('Expected the original 2008 validation rows.')
    ids, groups = set(), set()
    train_ids = {str(r['sample_id']) for r in training}
    train_texts = {' '.join(r['question'].split()) for r in training}
    for row in records:
        sid = str(row['sample_id'])
        text = row['question']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Missing validation question text.')
        group = ' '.join(text.split())
        if sid in ids or group in groups or sid in train_ids or group in train_texts:
            raise ValueError('Validation duplicates or train/validation overlap.')
        ids.add(sid)
        groups.add(group)
        if any(type(row['scores'][m]) not in (int, float) or row['scores'][m] not in (0, 1)
               for m in cfg['models']):
            raise ValueError('Validation scores must be binary.')
    eps = manifest['episodes']
    flat = [sid for ep in eps for sid in ep['sample_ids']]
    if (manifest['split'] != 'val' or manifest['seed'] != 2026
            or len(eps) != 20 or manifest['episode_length'] != 100
            or len({ep['episode_id'] for ep in eps}) != 20
            or any(len(ep['sample_ids']) != 100 for ep in eps)
            or len(set(flat)) != 2000 or not set(flat) <= ids):
        raise ValueError('Invalid frozen validation episode manifest.')


def load_inputs():
    source = read_json(ROOT/'source_manifest.json')
    for relative, expected in source['files'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError('Supplement file changed: '+relative)
    cfg = read_json(ROOT/'extension_config.proposed.json')
    validate_config(cfg)
    base = read_json(ROOT/'reference/config_frozen.json')
    for key in ('models', 'costs', 'budget', 'episode_length'):
        if cfg[key] != base[key]:
            raise ValueError('Extension and original config disagree: '+key)
    if cfg['rule']['lambda_candidates'] != [0, .002, .005, .01, .02, .05, .1, .2, .5, 1]:
        raise ValueError('Predeclared rule grid changed.')
    protocol = read_json(ROOT/'reference/protocol_manifest.json')
    manifest = read_json(ROOT/'reference/val_episodes.json')
    mixture = read_json(ROOT/'reference/mixture_weights.json')
    if (sha(ROOT/'reference/config_frozen.json') != protocol['config_sha256']
            or sha(ROOT/'reference/val_episodes.json') != protocol['files']['val_episodes.json']
            or sha(ROOT/'data/val.jsonl') != protocol['source_sha256']['val']
            or manifest['source_sha256'] != protocol['source_sha256']['val']
            or mixture['manifest_sha256'] != sha(ROOT/'reference/val_episodes.json')
            or mixture['config_sha256'] != protocol['config_sha256']
            or mixture['protocol_sha256'] != sha(ROOT/'reference/protocol_manifest.json')
            or mixture['models'] != cfg['models'] or mixture['costs'] != cfg['costs']
            or mixture['policy_seeds'] != [0, 1, 2]):
        raise ValueError('Original validation provenance mismatch.')
    train = load_training(ROOT.parent/'data/train.jsonl', cfg)
    val = [json.loads(line) for line in (ROOT/'data/val.jsonl').read_text(
        encoding='utf-8-sig').splitlines() if line.strip()]
    validate_validation(val, train, cfg, manifest)
    return cfg, base, manifest, mixture, train, val


def fit_binary(x, y, cfg):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(y)) == 1:
        return float(y.mean())
    model = LogisticRegression(C=cfg['predictor']['C'], solver='liblinear',
                               max_iter=cfg['predictor']['max_iter'],
                               random_state=cfg['predictor']['fold_seed'])
    model.fit(x, y)
    if (model.n_iter_ >= cfg['predictor']['max_iter']).any():
        raise ValueError('Predictor did not converge; do not silently use it.')
    return model


def fit_predictors(training, cfg):
    """The only fitting function: receives original TRAIN records, never validation."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    texts = [r['question'] for r in training]
    y = np.asarray([[r['scores'][m] for m in cfg['models']] for r in training], dtype=int)
    vectorizer = make_vectorizer(cfg)
    text_x = vectorizer.fit_transform(texts)
    scaler = StandardScaler()
    length_x = scaler.fit_transform(np.asarray([len(t) for t in texts], dtype=float).reshape(-1, 1))
    return {'models': cfg['models'], 'vectorizer': vectorizer, 'length_scaler': scaler,
            'text_estimators': [fit_binary(text_x, y[:, i], cfg) for i in range(7)],
            'length_estimators': [fit_binary(length_x, y[:, i], cfg) for i in range(7)],
            'prior_probabilities': y.mean(axis=0).tolist(),
            'fit_scope': 'original_training_split_only', 'training_rows': len(training)}


def predict_observable(bundle, observable_records):
    """Accept ID (joining only) and prompt only; labels are rejected at the boundary."""
    import numpy as np
    if not observable_records or any(set(r) != {'sample_id', 'question'} for r in observable_records):
        raise ValueError('Predictor accepts only joining ID and observable question text.')
    texts = [r['question'] for r in observable_records]
    xs = {'text': bundle['vectorizer'].transform(texts),
          'length': bundle['length_scaler'].transform(
              np.asarray([len(t) for t in texts], dtype=float).reshape(-1, 1))}
    matrices = {'prior': np.tile(bundle['prior_probabilities'], (len(texts), 1))}
    for family in ('text', 'length'):
        cols = []
        for estimator in bundle[family+'_estimators']:
            if isinstance(estimator, float):
                cols.append(np.full(len(texts), estimator))
            else:
                cols.append(estimator.predict_proba(xs[family])[:, list(estimator.classes_).index(1)])
        matrices[family] = np.column_stack(cols)
    result = {}
    for family in FAMILIES:
        rows = [{'sample_id': str(r['sample_id']), 'predicted_scores': matrices[family][i].tolist()}
                for i, r in enumerate(observable_records)]
        for row in rows:
            validate_prediction(row)
        result[family] = rows
    return result


def evaluate(records_by_id, manifest, cfg, policy, method, prediction_index=None,
             policy_seed=None, cost_penalty=None, collect_steps=False):
    """Reuse B's byte-identical budget environment; give policies public info only."""
    results, steps = [], []
    if prediction_index is not None:
        required = {sid for ep in manifest['episodes'] for sid in ep['sample_ids']}
        if not required <= set(prediction_index):
            raise ValueError('Missing predictions: do not silently fill them with priors.')
    for ep_index, ep in enumerate(manifest['episodes']):
        env = MultiModelBudgetEnv([records_by_id[sid] for sid in ep['sample_ids']],
                                  cfg['models'], cfg['costs'], cfg['budget'])
        policy.reset((0 if policy_seed is None else policy_seed)*SEED_STRIDE + ep_index)
        obs, info = env.reset()
        for position, sid in enumerate(ep['sample_ids']):
            probs = None if prediction_index is None else prediction_index[sid]
            public_obs = tuple(obs) if probs is None else tuple(obs)+tuple(probs)
            action = policy.act(public_obs, make_policy_info(info))
            obs, reward, done, truncated, info = env.step(action)
            if truncated or done != (position == len(ep['sample_ids'])-1):
                raise RuntimeError('Environment boundary mismatch.')
            if collect_steps:
                steps.append({'method': method, 'policy_seed': policy_seed,
                              'lambda': cost_penalty, 'episode_id': ep['episode_id'],
                              **info['last_step'], 'predicted_scores': probs})
        counts = Counter(step['action_index'] for step in env.ledger)
        answered = len(ep['sample_ids'])-counts[7]
        spent = sum(step['cost'] for step in env.ledger)
        if spent > cfg['budget'] or spent+info['remaining_budget'] != cfg['budget']:
            raise RuntimeError('Budget accounting mismatch.')
        results.append({'method': method, 'policy_seed': policy_seed,
                        'lambda': cost_penalty, 'episode_id': ep['episode_id'],
                        'request_count': len(ep['sample_ids']), 'total_reward': info['total_reward'],
                        'reward_per_request': info['total_reward']/len(ep['sample_ids']),
                        'spent_cost': spent, 'remaining_budget': info['remaining_budget'],
                        'answered_count': answered, 'coverage': answered/len(ep['sample_ids']),
                        'skip_count': counts[7], **{f'action_{i}_count': counts[i] for i in range(7)}})
    return results, steps


def summarize(method, rows, cost_penalty=None):
    n = len(rows)
    requests = sum(r['request_count'] for r in rows)
    return {'method': method, 'selected_lambda': cost_penalty,
            'episode_runs': n, 'mean_reward_per_request': sum(r['total_reward'] for r in rows)/requests,
            'mean_total_reward': sum(r['total_reward'] for r in rows)/n,
            'mean_spent_cost': sum(r['spent_cost'] for r in rows)/n,
            'coverage': sum(r['answered_count'] for r in rows)/requests,
            **{f'action_{i}_count': sum(r[f'action_{i}_count'] for r in rows) for i in range(7)},
            'skip_count': sum(r['skip_count'] for r in rows)}


def paired_comparison(left, right):
    def by_episode(rows):
        result = {}
        for row in rows:
            result.setdefault(row['episode_id'], []).append(row['reward_per_request'])
        return {key: sum(values)/len(values) for key, values in result.items()}
    a, b = by_episode(left), by_episode(right)
    if set(a) != set(b):
        raise ValueError('Paired episodes differ.')
    differences = [a[key]-b[key] for key in sorted(a)]
    return {'paired_episodes': len(differences),
            'mean_reward_per_request_difference': sum(differences)/len(differences),
            'higher_episode_count': sum(v > 1e-12 for v in differences),
            'lower_episode_count': sum(v < -1e-12 for v in differences),
            'tied_episode_count': sum(abs(v) <= 1e-12 for v in differences),
            'episode_differences': differences,
            'status': 'descriptive_selected_on_same_validation_not_significance_test'}


def check_shared_evaluator(records_by_id, manifest, cfg, mixture, actual_rows):
    from src.evaluate_multi import evaluate_policy
    for seed in mixture['policy_seeds']:
        reference = evaluate_policy(records_by_id, manifest, cfg,
            StaticMixturePolicy(cfg['costs'], mixture['probabilities']), seed, None, 'static_mixture')
        actual = [row for row in actual_rows if row['policy_seed'] == seed]
        for expected, obtained in zip(reference, actual):
            for key in ('episode_id', 'total_reward', 'spent_cost', 'remaining_budget',
                        'answered_count', 'skip_count', 'coverage', 'reward_per_request'):
                if expected[key] != obtained[key]:
                    raise RuntimeError('Original shared evaluator differs: '+key)
            for i in range(7):
                if expected[f'action_{i}_count'] != obtained[f'action_{i}_count']:
                    raise RuntimeError('Original action counts differ.')
        if len(actual) != len(reference):
            raise RuntimeError('Original shared evaluator episode count differs.')


def make_report(output, summary, comparisons):
    labels = {'static_mixture': '原静态混合（3个随机种子）', 'prior_reserve_rule': '训练均分＋预算规则',
              'length_reserve_rule': '长度预测＋预算规则', 'text_reserve_rule': '文本预测＋预算规则'}
    table = ''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in (
        labels[row['method']], '—' if row['selected_lambda'] is None else row['selected_lambda'],
        f"{row['mean_reward_per_request']:.2%}", f"{row['mean_spent_cost']:.2f}",
        f"{row['coverage']:.1%}", row['episode_runs']))+'</tr>' for row in summary)
    compare = ''.join('<li>'+html.escape(key)+f"：{value['mean_reward_per_request_difference']*100:+.3f} 个百分点；"
                      f"20回合中提高{value['higher_episode_count']}、降低{value['lower_episode_count']}、持平{value['tied_episode_count']}。"
                      '</li>' for key, value in comparisons.items())
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>阶段二：预测预算规则验证</title><style>body{font-family:"Microsoft YaHei",sans-serif;max-width:1100px;margin:36px auto;padding:0 20px;line-height:1.8;color:#20334b}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #d5dee8;text-align:left}th{background:#edf4fa}.note{background:#fff1d4;padding:16px}code{background:#edf4fa}.scroll{overflow:auto}</style>
<h1>阶段二：文本预测是否改善预算路由？</h1><p class="note">这是开发用验证集比较。三个规则分别在同一个验证集的10个λ候选中选出结果，因此表中的成绩包含调参影响，不能当作独立最终测试，也不能据此宣称显著提升。</p>
<h2>相同实验条件</h2><p>七模型，成本[1,1.5,3,4,4,5,50]，每回合100道题，预算300个仿真单位。沿用原20个验证回合，共2000条不同请求；2008条验证记录全部生成预测，另8条不参与回合评分。预测器仅用6025条训练记录拟合；不读取测试数据，不训练DQN。</p>
<p>选择规则：在支付本题成本后，先为以后每题保留最低调用成本；在可行模型中最大化 <code>预测答对概率 − λ×公开成本</code>。答错也扣成本。奖励仍为实际答对0/1，不扣λ惩罚。λ候选固定为[0,.002,.005,.01,.02,.05,.1,.2,.5,1]，按总奖励最高、费用最低、λ最小选择。</p>
<div class="scroll"><table><tr><th>策略</th><th>所选λ</th><th>每到达题得分</th><th>每回合平均成本</th><th>覆盖率</th><th>回合运行数</th></tr>'''+table+'''</table></div>
<p>静态混合沿用旧验证调参选定的25% Mistral＋75% Yi及相同预算保留规则，运行3个随机种子。另三种方法是确定性规则，各运行20回合；没有为它们伪造3个随机种子。静态策略曾搜索71个候选，三个新规则各搜索10个λ，搜索量不同；这里是开发比较。</p>
<h2>相同回合上的描述性差异</h2><ul>'''+compare+'''</ul><p>与静态混合配对时，先对同一回合的三个随机种子取平均，仍是20个不同回合，不把60次运行当成60个独立样本。所选λ也来自这20回合，以上差异仅供探索。</p>
<h2>怎么读结果</h2><p>文本规则优于长度规则，才支持文字内容具有额外价值；优于训练均分规则，才支持逐题预测的作用；优于静态混合，才说明当前开发设置下超过已有强基准。预测器Brier改善本身不证明上述任何一项。即使文本规则提高，也还没有证明DQN提高。</p>
<h2>文件与交接</h2><p><code>routing_summary.csv</code>：主表；<code>validation_summary.json</code>：比较结论与限制；<code>all_lambda_candidates.csv</code>：完整30个候选；<code>selected_steps.jsonl</code>：所选策略逐步决策；<code>predictions/val_text_predictions.jsonl</code>：B接入的七维预测。<code>predictor_bundle.joblib</code>保存仅训练集拟合的两种预测器；不是训练集OOF特征，不应据此反推训练集概率用于DQN训练。</p></html>'''
    (output/'validation_report.html').write_text(page, encoding='utf-8')


def run(output, cfg, base, manifest, mixture, train, val):
    import joblib
    import numpy as np
    import sklearn
    output = Path(output)
    if output.exists():
        raise ValueError('Output already exists. Preserve it and select a NEW --output folder.')
    if output == ROOT or ROOT not in output.resolve().parents:
        raise ValueError('Output must be a new folder inside this supplement.')
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    try:
        print('Fitting text and length predictors on 6025 TRAIN rows only...', flush=True)
        bundle = fit_predictors(train, cfg)
        bundle_path = output/'predictor_bundle.joblib'
        joblib.dump(bundle, bundle_path, compress=3)
        observable = [{'sample_id': str(r['sample_id']), 'question': r['question']} for r in val]
        predictions = predict_observable(bundle, observable)
        # The persisted bundle must reproduce the same probabilities after loading.
        reloaded = predict_observable(joblib.load(bundle_path), observable)
        if reloaded != predictions:
            raise RuntimeError('Saved predictor reload differs.')
        pred_dir = output/'predictions'
        pred_dir.mkdir()
        for family, rows in predictions.items():
            path = pred_dir/f'val_{family}_predictions.jsonl'
            dump_lines(path, rows)
            dump(pred_dir/f'val_{family}_manifest.json', {
                'status': 'DEVELOPMENT_VALIDATION_NOT_FINAL_TEST', 'split': 'val',
                'models': cfg['models'], 'row_count': len(rows), 'prediction_source': 'full_train_fit',
                'feature_version': {'text': 'tfidf_lr_pred7_fulltrain_v1',
                                    'length': 'length_lr_pred7_fulltrain_v1',
                                    'prior': 'train_mean_pred7_v1'}[family],
                'source_train_sha256': sha(ROOT.parent/'data/train.jsonl'),
                'source_split_sha256': sha(ROOT/'data/val.jsonl'),
                'prediction_sha256': sha(path), 'predictor_bundle_sha256': sha(bundle_path),
                'fit_rows': len(train), 'fit_fields': ['training.question', 'training.scores'],
                'inference_fields': ['question'], 'sample_id_use': 'joining_only_not_feature',
                'validation_labels_used_for_predictor_fit': False,
                'calibration_proven': False, 'test_read': False,
                'script_sha256': sha(__file__), 'extension_config_sha256': sha(ROOT/'extension_config.proposed.json'),
                'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__,
                'numpy_version': np.__version__})
        print('Validation probabilities saved: 2008 rows x 7 models per family.', flush=True)
        indexed = {family: {r['sample_id']: r['predicted_scores'] for r in rows}
                   for family, rows in predictions.items()}
        records_by_id = {str(r['sample_id']): r for r in val}
        all_episodes, candidate_summaries = [], []
        selected, selected_episodes, selected_steps = [], {}, []
        static_rows = []
        for seed in mixture['policy_seeds']:
            rows, steps = evaluate(records_by_id, manifest, cfg,
                StaticMixturePolicy(cfg['costs'], mixture['probabilities']), 'static_mixture',
                policy_seed=seed, collect_steps=True)
            static_rows.extend(rows)
            selected_steps.extend(steps)
        check_shared_evaluator(records_by_id, manifest, base, mixture, static_rows)
        static_summary = summarize('static_mixture', static_rows)
        if (abs(static_summary['mean_total_reward']-mixture['validation_mean_total_reward']) > 1e-10
                or abs(static_summary['mean_spent_cost']-mixture['validation_mean_spent_cost']) > 1e-10):
            raise RuntimeError('Static mixture does not reproduce previous validation result.')
        selected.append(static_summary)
        selected_episodes['static_mixture'] = static_rows
        all_episodes.extend(static_rows)
        for family in FAMILIES:
            method = family+'_reserve_rule'
            candidates = []
            for penalty in cfg['rule']['lambda_candidates']:
                rows, _ = evaluate(records_by_id, manifest, cfg,
                    PredictedReserveRule(cfg['costs'], penalty), method,
                    indexed[family], cost_penalty=penalty)
                summary = summarize(method, rows, penalty)
                candidates.append(summary)
                all_episodes.extend(rows)
                print(f"{family:6} lambda={penalty:g}: reward={summary['mean_reward_per_request']:.4f}, "
                      f"cost={summary['mean_spent_cost']:.2f}", flush=True)
            candidate_summaries.extend(candidates)
            winner = min(candidates, key=lambda r: (-r['mean_reward_per_request'],
                                                   r['mean_spent_cost'], r['selected_lambda']))
            penalty = winner['selected_lambda']
            rows, steps = evaluate(records_by_id, manifest, cfg,
                PredictedReserveRule(cfg['costs'], penalty), method,
                indexed[family], cost_penalty=penalty, collect_steps=True)
            if summarize(method, rows, penalty) != winner:
                raise RuntimeError('Selected deterministic candidate did not reproduce.')
            selected.append(winner)
            selected_episodes[method] = rows
            selected_steps.extend(steps)
        comparisons = {
            '文本规则减长度规则': paired_comparison(selected_episodes['text_reserve_rule'], selected_episodes['length_reserve_rule']),
            '文本规则减均分规则': paired_comparison(selected_episodes['text_reserve_rule'], selected_episodes['prior_reserve_rule']),
            '文本规则减静态混合': paired_comparison(selected_episodes['text_reserve_rule'], selected_episodes['static_mixture'])}
        dump_csv(output/'routing_summary.csv', selected)
        dump_csv(output/'all_lambda_candidates.csv', candidate_summaries)
        dump_lines(output/'all_candidate_episodes.jsonl', all_episodes)
        dump_lines(output/'selected_episodes.jsonl', [r for rows in selected_episodes.values() for r in rows])
        dump_lines(output/'selected_steps.jsonl', selected_steps)
        dump(output/'selected_rules.json', {
            'status': 'SELECTED_ON_EXISTING_VALIDATION_ONLY_NOT_FINAL_FROZEN',
            'models': cfg['models'], 'costs': cfg['costs'], 'budget': cfg['budget'],
            'episode_length': cfg['episode_length'], 'rule': cfg['rule'],
            'selected_lambda': {r['method']: r['selected_lambda'] for r in selected if r['selected_lambda'] is not None},
            'static_mixture_probabilities': mixture['probabilities'],
            'state_order': cfg['state_order'], 'train_state_source': 'existing_training_OOF_only',
            'validation_state_source': 'predictions/val_text_predictions.jsonl',
            'not_a_DQN_checkpoint': True})
        result = {'status': 'COMPLETE_EXPLORATORY_VALIDATION_NOT_FINAL_TEST',
            'train_rows': len(train), 'val_predictions_rows': len(val), 'evaluated_distinct_questions': 2000,
            'validation_episodes': 20, 'rules_lambda_candidates_each': 10,
            'all_candidate_episode_runs': len(all_episodes), 'selected_episode_runs': sum(map(len, selected_episodes.values())),
            'selected_step_rows': len(selected_steps), 'summary': selected, 'paired_comparisons': comparisons,
            'static_matches_original_shared_evaluator': True, 'static_matches_original_saved_result': True,
            'predictor_reload_reproduces_predictions': True, 'test_read': False, 'dqn_trained': False,
            'limits': ['Rule lambdas selected on the same validation episodes reported here.',
                      'Existing validation was already used for old model and baseline selection.',
                      'Old static mixture searched 71 candidates; each new rule searched 10 lambdas.',
                      'No independent final-test or statistical-significance claim.',
                      'No evidence of DQN improvement from this experiment.',
                      'Predicted probabilities are not assumed calibrated.'],
            'elapsed_seconds': time.perf_counter()-start}
        dump(output/'validation_summary.json', result)
        make_report(output, selected, comparisons)
        files = {str(p.relative_to(output)).replace('\\', '/'): sha(p)
                 for p in output.rglob('*') if p.is_file()}
        dump(output/'run_manifest.json', {'status': result['status'],
            'source_manifest_sha256': sha(ROOT/'source_manifest.json'),
            'train_sha256': sha(ROOT.parent/'data/train.jsonl'),
            'validation_sha256': sha(ROOT/'data/val.jsonl'),
            'validation_episodes_sha256': sha(ROOT/'reference/val_episodes.json'),
            'script_sha256': sha(__file__), 'files': files, 'test_read': False})
        print('VALIDATION COMPLETE:', output.resolve())
        print('Open:', (output/'validation_report.html').resolve())
        print('Development comparison only; not a final test or a DQN result.')
        return result
    except Exception as exc:
        dump(output/'FAILED.json', {'status': 'INCOMPLETE_DO_NOT_USE', 'error': str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'results/validation_rule_v1')
    args = parser.parse_args(argv)
    try:
        inputs = load_inputs()
        import sklearn
        import joblib
        print('CHECK PASSED: train 6025, validation 2008, frozen episodes 20 x 100.')
        print('Seven models, costs [1,1.5,3,4,4,5,50], budget 300. sklearn', sklearn.__version__)
        if args.check_only:
            print('Check only: no fitting, no files written, no test data read.')
            return 0
        output = args.output if args.output.is_absolute() else ROOT/args.output
        run(output, *inputs)
        return 0
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as exc:
        print('ERROR:', str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
