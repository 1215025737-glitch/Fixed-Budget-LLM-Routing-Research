"""Select a static mixture on the frozen VALIDATION split via B's shared evaluator.

--check-only works now without the new environment or PyTorch.
Actual tuning requires evaluate_multi.evaluate_policy to return list[episode_result].
No test-set scores are read, no DQN is trained, and A07 is not auto-confirmed.
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import importlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from protocol_lib import (digest, load_json, validate_config, validate_approvals,
                          mixture_candidates, to_half_ticks)
from baselines_multi import make_policy


def load_inputs(root, config_name='config_frozen.json', protocol_name='artifacts/protocol'):
    root = Path(root).resolve()
    config_path = root / config_name
    protocol_dir = root / protocol_name
    cfg = load_json(config_path)
    validate_config(cfg)
    validate_approvals(cfg, load_json(root / 'agreements.json'))
    protocol_path = protocol_dir / 'protocol_manifest.json'
    protocol = load_json(protocol_path)
    config_hash = digest(config_path.read_bytes())
    if protocol['config_sha256'] != config_hash:
        raise ValueError('Frozen config differs from protocol; do not mix versions.')
    paths = {name: protocol_dir / name for name in ['val_episodes.json', 'mixture_candidates.json']}
    for name, path in paths.items():
        if digest(path.read_bytes()) != protocol['files'][name]:
            raise ValueError('Protocol file hash mismatch: ' + name)
    manifest = load_json(paths['val_episodes.json'])
    candidates = load_json(paths['mixture_candidates.json'])
    if manifest['split'] != 'val':
        raise ValueError('Static-mixture selection accepts validation data only.')
    if candidates != mixture_candidates(len(cfg['models'])):
        raise ValueError('Candidate values/order differ from the frozen protocol.')
    if (manifest['episode_count'] != cfg['evaluation_episodes']
            or manifest['episode_length'] != cfg['episode_length']
            or manifest['seed'] != cfg['validation_manifest_seed']):
        raise ValueError('Validation manifest settings differ from frozen config.')
    episodes = manifest['episodes']
    if len(episodes) != cfg['evaluation_episodes']:
        raise ValueError('Validation episode count mismatch.')
    episode_ids = [ep['episode_id'] for ep in episodes]
    sample_ids = [sid for ep in episodes for sid in ep['sample_ids']]
    if (len(set(episode_ids)) != len(episode_ids)
            or any(len(ep['sample_ids']) != cfg['episode_length'] for ep in episodes)
            or len(sample_ids) != len(set(sample_ids))):
        raise ValueError('Duplicate or incomplete validation episodes.')
    raw = (root / 'data/val.jsonl').read_bytes()
    if (digest(raw) != protocol['source_sha256']['val']
            or manifest['source_sha256'] != digest(raw)):
        raise ValueError('Validation source data hash mismatch.')
    records = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    records_by_id = {str(row['sample_id']): row for row in records}
    if len(records_by_id) != len(records) or not set(sample_ids) <= set(records_by_id):
        raise ValueError('Validation IDs are missing or duplicated.')
    # Only validation data are loaded. No data/test.jsonl is opened by this module.
    return {
        'root': root, 'config': cfg, 'config_sha256': config_hash,
        'protocol_sha256': digest(protocol_path.read_bytes()),
        'manifest_sha256': digest(paths['val_episodes.json'].read_bytes()),
        'manifest': manifest, 'candidates': candidates, 'records_by_id': records_by_id,
    }


def _integer(value, name):
    if type(value) is not int:
        raise ValueError(name + ' must be a Python integer in evaluator return rows.')
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number.')
    return float(value)


def validate_episode_rows(rows, inputs, seed):
    """Catch incomplete, mixed-version, miscounted or cost-inconsistent evaluation."""
    cfg = inputs['config']
    if not isinstance(rows, list):
        raise ValueError('Shared evaluator must return list[episode_result], not a path/summary.')
    expected_ids = {ep['episode_id'] for ep in inputs['manifest']['episodes']}
    actual_ids = [row['episode_id'] for row in rows]
    if len(rows) != len(expected_ids) or set(actual_ids) != expected_ids:
        raise ValueError('Missing, duplicate or wrong validation episode IDs.')
    cost_ticks = [to_half_ticks(c) for c in cfg['costs']]
    initial_ticks = to_half_ticks(cfg['budget'])
    for row in rows:
        for field in ['config_sha256', 'protocol_sha256', 'manifest_sha256']:
            if row[field] != inputs[field]:
                raise ValueError('Evaluator provenance mismatch: ' + field)
        if (row['method'] != 'static_mixture' or row['policy_seed'] != seed
                or row['training_seed'] is not None or row['checkpoint_sha256'] is not None):
            raise ValueError('Wrong method/seed/checkpoint metadata for validation mixture.')
        n = _integer(row['request_count'], 'request_count')
        answered = _integer(row['answered_count'], 'answered_count')
        skipped = _integer(row['skip_count'], 'skip_count')
        counts = [_integer(row[f'action_{i}_count'], f'action_{i}_count')
                  for i in range(len(cfg['models']))]
        if (n != cfg['episode_length'] or answered < 0 or skipped < 0
                or min(counts) < 0 or sum(counts) != answered or answered + skipped != n):
            raise ValueError('Invalid request/answer/action counts.')
        reward = _number(row['total_reward'], 'total_reward')
        if not 0 <= reward <= answered or not reward.is_integer():
            raise ValueError('HellaSwag cumulative reward must be an integer in [0,answered].')
        spent_ticks = to_half_ticks(row['spent_cost'])
        remaining_ticks = to_half_ticks(row['remaining_budget'])
        if (spent_ticks != sum(c * count for c, count in zip(cost_ticks, counts))
                or spent_ticks < 0 or remaining_ticks < 0
                or spent_ticks + remaining_ticks != initial_ticks):
            raise ValueError('Episode costs are inconsistent with frozen costs or budget.')
        expected_rates = {'reward_per_request': reward / n, 'coverage': answered / n}
        for field, expected in expected_rates.items():
            if not math.isclose(_number(row[field], field), expected, rel_tol=0, abs_tol=1e-6):
                raise ValueError('Incorrect derived metric: ' + field)
        conditional = row['score_per_answered']
        if answered == 0:
            if conditional is not None:
                raise ValueError('score_per_answered must be null if no requests answered.')
        elif not math.isclose(_number(conditional, 'score_per_answered'), reward / answered,
                              rel_tol=0, abs_tol=1e-6):
            raise ValueError('Incorrect score_per_answered.')
    return rows


def summarize_candidate(candidate, seed_rows, inputs):
    """Equal episode counts/seeds make total-reward ranking exactly match means."""
    seeds = inputs['config']['baseline_seeds']
    if set(seed_rows) != set(seeds):
        raise ValueError('Missing or unexpected policy seed.')
    rows = []
    for seed in seeds:
        rows.extend(validate_episode_rows(seed_rows[seed], inputs, seed))
    total_reward = sum(int(row['total_reward']) for row in rows)
    total_cost_ticks = sum(to_half_ticks(row['spent_cost']) for row in rows)
    return {
        'candidate_id': candidate['candidate_id'], 'label': candidate['label'],
        'probabilities': candidate['probabilities'], 'evaluated_episodes': len(rows),
        'total_reward': total_reward, 'total_cost_ticks': total_cost_ticks,
        'mean_total_reward': total_reward / len(rows),
        'mean_reward_per_request': total_reward / (len(rows) * inputs['config']['episode_length']),
        'mean_spent_cost': total_cost_ticks / (2 * len(rows)),
    }


def rank_candidates(summaries, candidates):
    expected = {c['candidate_id'] for c in candidates}
    actual = [s['candidate_id'] for s in summaries]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('All predefined candidates must finish before selecting a winner.')
    return sorted(summaries, key=lambda s: (
        -s['total_reward'], s['total_cost_ticks'], s['candidate_id']))


def _dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def tune(inputs, output_dir, evaluate_policy):
    """Evaluate all 71 candidates through the SAME evaluator used for DQN/baselines."""
    target = Path(output_dir)
    if target.exists():
        raise ValueError('Output exists. Preserve the old run and choose a new --output path.')
    target.mkdir(parents=True, exist_ok=False)
    cfg = inputs['config']
    summaries = []
    combined_path = target / 'validation_episodes_with_candidate.jsonl'
    try:
        with combined_path.open('w', encoding='utf-8') as combined:
            for candidate in inputs['candidates']:
                cid = candidate['candidate_id']
                seed_rows = {}
                for seed in cfg['baseline_seeds']:
                    policy = make_policy('static_mixture', cfg,
                                         probabilities=candidate['probabilities'])
                    directory = target / f'candidate_{cid:03d}' / f'seed_{seed}'
                    # The shared evaluator creates its new output directory.
                    rows = evaluate_policy(
                        inputs['records_by_id'], inputs['manifest'], cfg, policy,
                        seed, str(directory), method_name='static_mixture',
                        training_seed=None, checkpoint_path=None)
                    validate_episode_rows(rows, inputs, seed)
                    seed_rows[seed] = rows
                    # The original row schema is unchanged; candidate metadata wraps it.
                    for row in rows:
                        combined.write(json.dumps({'candidate_id': cid, 'episode_result': row},
                                                  ensure_ascii=False) + '\n')
                summary = summarize_candidate(candidate, seed_rows, inputs)
                summaries.append(summary)
                _dump(target / 'completed_candidates.json', summaries)
                print(f"Candidate {cid+1}/{len(inputs['candidates'])}: "
                      f"validation reward={summary['mean_total_reward']:.4f}")
        ranked = rank_candidates(summaries, inputs['candidates'])
        winner = ranked[0]
        _dump(target / 'candidate_summary.json', ranked)
        fields = ['candidate_id', 'label', 'evaluated_episodes', 'total_reward',
                  'mean_total_reward', 'mean_reward_per_request', 'mean_spent_cost', 'probabilities']
        with (target / 'candidate_summary.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in ranked:
                writer.writerow({**row, 'probabilities': json.dumps(row['probabilities'])})
        result = {
            'status': 'selected_on_validation_only',
            'selected_at_local': datetime.now().astimezone().isoformat(timespec='seconds'),
            'candidate_id': winner['candidate_id'], 'probabilities': winner['probabilities'],
            'models': cfg['models'], 'costs': cfg['costs'], 'budget': cfg['budget'],
            'config_sha256': inputs['config_sha256'], 'protocol_sha256': inputs['protocol_sha256'],
            'manifest_sha256': inputs['manifest_sha256'],
            'candidate_count': len(inputs['candidates']), 'policy_seeds': cfg['baseline_seeds'],
            'validation_episodes_per_seed': cfg['evaluation_episodes'],
            'selection_rule': 'highest mean reward; then lowest mean cost; then smallest candidate ID',
            'validation_mean_total_reward': winner['mean_total_reward'],
            'validation_mean_spent_cost': winner['mean_spent_cost'],
            'raw_validation_rows_sha256': digest(combined_path.read_bytes()),
            'note': 'Not a final-test result. A07 remains a separate joint confirmation.',
        }
        _dump(target / 'mixture_weights.json', result)
        return result
    except Exception as exc:
        _dump(target / 'FAILED.json', {'status': 'incomplete_no_selection',
                                      'error_type': type(exc).__name__, 'error': str(exc),
                                      'completed_candidates': len(summaries)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config_frozen.json')
    parser.add_argument('--protocol', default='artifacts/protocol')
    parser.add_argument('--output', default='results/validation/mixture')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    inputs = load_inputs(ROOT, args.config, args.protocol)
    cfg = inputs['config']
    total = len(inputs['candidates']) * len(cfg['baseline_seeds']) * cfg['evaluation_episodes']
    print('Frozen validation inputs OK.')
    print('Costs:', cfg['costs'], 'budget:', cfg['budget'])
    print('Candidates:', len(inputs['candidates']), 'policy seeds:', cfg['baseline_seeds'],
          'episodes per seed:', cfg['evaluation_episodes'], 'total episode evaluations:', total)
    print('No test-set scores loaded. No checkpoint or A07 changed.')
    if args.check_only:
        print('CHECK ONLY: no candidate evaluated and no weights selected.')
        return 0
    try:
        evaluate_policy = importlib.import_module('evaluate_multi').evaluate_policy
    except (ModuleNotFoundError, AttributeError) as exc:
        raise ValueError('B must first supply src/evaluate_multi.py with evaluate_policy. '
                         'Use --check-only until it is available.') from exc
    result = tune(inputs, ROOT / args.output, evaluate_policy)
    print('Selected candidate:', result['candidate_id'])
    print('Probabilities:', result['probabilities'])
    print('Saved:', ROOT / args.output / 'mixture_weights.json')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise SystemExit('Not completed: ' + str(exc))
