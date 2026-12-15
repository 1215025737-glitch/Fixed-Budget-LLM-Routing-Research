"""Verify the final archive; optionally replay all frozen evaluations."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_traces(path, group_key, expected_groups, expected_rows):
    groups = defaultdict(list)
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            groups[(row[group_key], row['episode_id'])].append(row)
    require(len(groups) == expected_groups, f'{path.name}: episode count')
    require(sum(map(len, groups.values())) == expected_rows, f'{path.name}: step count')
    costs = [1, 1.5, 3, 4, 4, 5, 50, 0]
    for key, rows in groups.items():
        budget, reward = 300, 0
        require(len(rows) == 100, f'{key}: episode length')
        for index, row in enumerate(rows):
            action = row['action_index']
            require(0 <= action < 8 and row['cost'] == costs[action], f'{key}: action/cost')
            require(row['request_index'] == index and row['budget_before'] == budget, f'{key}: order/budget')
            budget -= row['cost']
            reward += row['reward']
            require(budget >= 0 and row['budget_after'] == budget, f'{key}: overspend')
            require(row['total_reward'] == reward, f'{key}: reward ledger')
    return {'episodes': len(groups), 'steps': expected_rows, 'budget_and_reward_ledgers': True}

def verify_archive():
    manifest = read(ROOT / 'final_manifest.json')
    for name, entry in manifest['files'].items():
        p = ROOT / name
        require(p.is_file(), f'Missing file: {name}')
        require(p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256'], f'Changed file: {name}')
    print(f"Verified {len(manifest['files'])} frozen files.", flush=True)
    for name, expected in read(ROOT / 'handoff_manifest.json')['files'].items():
        require(sha(ROOT / name) == expected, f'Original handoff changed: {name}')

    base = ROOT / 'text_routing_tuned_test/recorded_test'
    supp = ROOT / 'text_guided_supplement/recorded_B'
    old = read(base / 'run.json')
    new = read(supp / 'test_summary.json')['result']
    derived = list(old['methods']) + [{
        'method': 'text_reserve_guided_DQN', 'groups': len(new['seeds']),
        **{k: new[k] for k in ('score', 'sample_std_across_seeds', 'mean_cost', 'coverage')},
    }]
    derived.sort(key=lambda r: (-r['score'], r['mean_cost'], r['method']))
    final = read(ROOT / 'results/final_results.json')
    require(len(derived) == len(final['methods']) == 17, 'Method count')
    for rank, (reference, recorded) in enumerate(zip(derived, final['methods']), 1):
        require(all(recorded[k] == v for k, v in reference.items()) and recorded['rank'] == rank, 'Final ranking source mismatch')
    with (ROOT / 'results/final_ranking.csv').open(encoding='utf-8-sig', newline='') as stream:
        table = list(csv.DictReader(stream))
    require(len(table) == 17, 'CSV method count')
    for recorded, row in zip(final['methods'], table):
        require(all(row[k] == ('' if v is None else str(v)) for k, v in recorded.items()), 'CSV/JSON mismatch')

    files = ('methods.csv', 'episodes.csv', 'steps.jsonl', 'predictions.json', 'run.json')
    a_base = ROOT / 'reproduction_evidence/A_unified_test/A_test_results'
    require(all(sha(a_base / name) == sha(base / name) for name in files), 'A unified test reproduction differs')
    a_text = ROOT / 'reproduction_evidence/A_text_guided'
    require(read(a_text / 'test_summary.json')['result'] == new, 'A text supplement scores differ')
    require(read(a_text / 'frozen_text_guided_selection.json')['candidates'] ==
            read(supp / 'frozen_text_guided_selection.json')['candidates'], 'A/B validation candidates differ')
    require(sha(a_text / 'test_steps.jsonl') == sha(supp / 'test_steps.jsonl'), 'A/B supplement actions differ')
    audit = {
        'original_methods': verify_traces(base / 'steps.jsonl', 'run_id', 560, 56000),
        'supplement': verify_traces(supp / 'test_steps.jsonl', 'seed', 60, 6000),
        'method_count': 17, 'A_B_recorded_evaluation_matches': True,
    }
    print('Verified 17-method ranking, 620 episodes, 62,000 decisions, and A/B recorded reproduction.', flush=True)
    return audit

def reproduce():
    generated = ROOT / 'reproduction_outputs'
    require(not generated.exists() and not (ROOT / 'text_routing_tuned_test/test').exists(),
            'Replay output exists. Extract the archive into a new directory for a fresh replay.')
    generated.mkdir()
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    commands = [
        ['text_routing_tuned_test/score_search.py', 'test', '--package', 'input_bundle', '--repo', 'v5_reference'],
        ['text_guided_supplement/text_guided_dqn.py', 'freeze', '--bundle', '.', '--output', 'reproduction_outputs/text_guided'],
        ['text_guided_supplement/text_guided_dqn.py', 'test', '--bundle', '.', '--output', 'reproduction_outputs/text_guided'],
    ]
    for index, command in enumerate(commands, 1):
        print(f'Replay {index}/3: {command[0]} {command[1]}', flush=True)
        with (generated / f'command_{index}.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-X', 'utf8', '-B', *command], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    original = ROOT / 'text_routing_tuned_test/recorded_test'
    replay = ROOT / 'text_routing_tuned_test/test'
    original_files = {name: sha(original / name) == sha(replay / name)
                      for name in ('methods.csv', 'episodes.csv', 'steps.jsonl', 'predictions.json', 'run.json')}
    require(all(original_files.values()), 'Original 16-method replay differs; preserve logs for inspection.')
    expected = ROOT / 'text_guided_supplement/recorded_B'
    actual = generated / 'text_guided'
    expected_freeze = read(expected / 'frozen_text_guided_selection.json')
    actual_freeze = read(actual / 'frozen_text_guided_selection.json')
    checks = {
        'validation_candidates': expected_freeze['candidates'] == actual_freeze['candidates'],
        'validation_baseline': expected_freeze['validation_text_rule_baseline'] == actual_freeze['validation_text_rule_baseline'],
        'validation_winner': expected_freeze['winner'] == actual_freeze['winner'],
        'test_result': read(expected / 'test_summary.json')['result'] == read(actual / 'test_summary.json')['result'],
        'test_comparisons': read(expected / 'test_summary.json')['comparisons_with_B_recorded_results'] ==
                            read(actual / 'test_summary.json')['comparisons_with_B_recorded_results'],
        'test_actions_bytes': sha(expected / 'test_steps.jsonl') == sha(actual / 'test_steps.jsonl'),
    }
    report = {'status': 'PASS' if all(checks.values()) else 'DIFFERENCE',
              'original_16_files_byte_identical': original_files, 'text_supplement': checks,
              'new_environment': read(actual / 'test_summary.json')['environment'],
              'scope': 'Fixed existing checkpoints; evaluation replay, no retraining.'}
    (generated / 'reproduction_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    require(all(checks.values()), 'Text supplement replay differs; inspect reproduction_outputs.')
    print('PASS: all 17 methods reproduced; validation choices, episode results and decision traces match.', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reproduce', action='store_true', help='Replay frozen original and supplementary evaluations.')
    args = parser.parse_args()
    verify_archive()
    if args.reproduce:
        reproduce()

if __name__ == '__main__':
    main()
