"""Evaluate frozen A/B smoke checkpoints on one CPU runtime; no training or test data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'runtime'))
from environment_info import collect_environment


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def verify_package():
    for name, expected in read(ROOT / 'package_manifest.json')['files'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Package file hash mismatch: '+name)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate_run(label, folder, config, train_inputs, val, manifest, provenance):
    import torch
    from src.dqn_agent import DQNAgent
    from src.multi_model_env import make_policy_info
    from src.smoke_prediction_dqn import environment

    run = read(folder / 'run.json')
    saved_config = read(folder / 'config.json')
    assert saved_config == config, label+': configuration differs from validated B2 configuration'
    config_sha = sha(folder / 'config.json')
    assert config_sha == run['config_sha256'], label+': config hash differs'
    assert sha(folder / 'best.pt') == run['checkpoint_sha256'], label+': checkpoint hash differs'
    for field in ('extension_proposal_sha256', 'base_config_sha256', 'base_protocol_sha256',
                  'validation_episode_manifest_sha256', 'train', 'val'):
        assert run[field] == provenance[field], label+': provenance differs: '+field
    assert run['state_dim'] == 10 and run['action_dim'] == 8
    agent = DQNAgent(config, config_sha256=config_sha, seed=run['seed'], device='cpu')
    agent.load(folder / 'best.pt', config)
    episodes, trace = [], []
    for ep in manifest['episodes']:
        records = [val.records_by_id[sid] for sid in ep['sample_ids']]
        env = environment(config, records, val.predictions_by_id)
        obs, info = env.reset()
        while not env.done:
            policy_info = make_policy_info(info)
            obs, _, _, _, info = env.step(agent.act(obs, policy_info['action_mask'], epsilon=0.0))
        assert len(obs) == 10 and obs[-7:] == (0.0,)*7
        spent = sum(step['cost'] for step in env.ledger)
        assert spent + info['remaining_budget'] == config['budget'] and info['remaining_budget'] >= 0
        answered = sum(step['model_id'] is not None for step in env.ledger)
        episodes.append({'run': label, 'episode_id': ep['episode_id'], 'total_reward': info['total_reward'],
                         'reward_per_request': info['total_reward']/len(records), 'spent_cost': spent,
                         'coverage': answered/len(records), 'answered_count': answered})
        trace.extend({'run': label, 'episode_id': ep['episode_id'], **step} for step in env.ledger)
    score = mean(row['reward_per_request'] for row in episodes)
    declared = run['best_development_validation']
    logs = [json.loads(line) for line in (folder/'validation.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    selected = [r for r in logs if r['episode'] == declared['episode']]
    assert len(selected) == 1
    saved_episodes = {r['episode_id']: r for r in selected[0]['episode_results']}
    per_episode_match = set(saved_episodes) == {r['episode_id'] for r in episodes} and all(
        r['total_reward'] == saved_episodes[r['episode_id']]['total_reward'] and
        r['spent_cost'] == saved_episodes[r['episode_id']]['spent_cost'] and
        abs(r['coverage']-saved_episodes[r['episode_id']]['coverage']) < 1e-12 for r in episodes)
    summary = {'run': label, 'mean_reward_per_request': score,
               'mean_spent_cost': mean(r['spent_cost'] for r in episodes),
               'coverage': mean(r['coverage'] for r in episodes),
               'historical_declared_score': declared['mean_reward_per_request'],
               'score_matches_historical': abs(score-declared['mean_reward_per_request']) < 1e-12,
               'all_20_episode_metrics_match_historical': per_episode_match,
               'checkpoint_sha256': sha(folder/'best.pt'), 'training_python': run['python_version'],
               'training_torch': run['torch_version'], 'evaluation_device': 'cpu'}
    return summary, episodes, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b-run', type=Path, default=ROOT/'B_run')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--a-only', action='store_true', help='A checkpoint verification only; not an A/B comparison.')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    verify_package()
    from src.text_prediction_inputs import load_delivery
    config, train, val, manifest, provenance = load_delivery(ROOT/'runtime', ROOT/'delivery')
    required = ['config.json','run.json','best.pt','validation.jsonl','train.jsonl','loss.jsonl']
    runs = [('A',ROOT/'A_run')]
    if not args.a_only:
        missing = [name for name in required if not (args.b_run/name).is_file()]
        if missing:
            raise ValueError('B_run lacks files: '+', '.join(missing)+'. Copy B original 30-episode outputs here; do not copy A files.')
        runs.append(('B', args.b_run))
    if args.check_only:
        print('PASS: package hashes, train/validation predictions, fixed 20 episodes and required run files checked.')
        print('Mode:', 'A_ONLY_NOT_AB_COMPARISON' if args.a_only else 'A_AND_B')
        return
    if args.output is None:
        raise ValueError('--output is required; choose a new directory')
    if args.output.exists():
        raise ValueError('Output already exists; use a new folder to preserve previous results')
    # Validate every requested checkpoint before writing a result directory.
    results = [evaluate_run(label, folder, config, train, val, manifest, provenance) for label,folder in runs]
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'evaluation_environment.json', collect_environment())
    write_csv(args.output/'summary.csv', [r[0] for r in results])
    write_csv(args.output/'episodes.csv', [row for r in results for row in r[1]])
    with (args.output/'steps.jsonl').open('w', encoding='utf-8') as handle:
        for result in results:
            for row in result[2]:
                handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    dump(args.output/'run.json', {'status':'DEVELOPMENT_FIXED_CHECKPOINT_SAME_RUNTIME_EVALUATION',
        'mode':'A_ONLY_NOT_AB_COMPARISON' if args.a_only else 'A_AND_B',
        'training_performed':False,'test_data_read':False,'fixed_validation_episodes':20,
        'provenance':provenance,'summary':[r[0] for r in results]})
    for s,_,_ in results:
        print(f"{s['run']}: score={s['mean_reward_per_request']:.4f}, cost={s['mean_spent_cost']:.3f}, coverage={s['coverage']:.2%}, all_20_match={s['all_20_episode_metrics_match_historical']}")
    print('Saved:',args.output.resolve())


if __name__ == '__main__':
    try:
        main()
    except (AssertionError, ValueError, OSError, KeyError, ImportError) as e:
        print('STOP:',str(e), file=sys.stderr)
        sys.exit(1)
