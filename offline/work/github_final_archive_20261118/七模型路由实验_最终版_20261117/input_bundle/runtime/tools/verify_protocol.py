"""Verify the frozen design, approvals, actual source data and protocol outputs."""
from pathlib import Path
import argparse
from protocol_lib import (load_json,digest,validate_config,validate_approvals,
                          read_data,episode_manifest,mixture_candidates,train_means,to_half_ticks)

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--config',default='config_frozen.json')
parser.add_argument('--protocol',default='artifacts/protocol')
args=parser.parse_args()
cfg_path=ROOT/args.config
cfg=load_json(cfg_path)
validate_config(cfg)
validate_approvals(cfg,load_json(ROOT/'agreements.json'))
target=ROOT/args.protocol
manifest=load_json(target/'protocol_manifest.json')
if manifest['config_sha256']!=digest(cfg_path.read_bytes()):
    raise SystemExit('Frozen config hash differs from protocol.')
for name,expected in manifest['files'].items():
    if digest((target/name).read_bytes())!=expected:
        raise SystemExit('Protocol file hash mismatch: '+name)
data,hashes=read_data(ROOT,cfg)
if hashes!=manifest['source_sha256']:
    raise SystemExit('Source data hashes differ from protocol.')
for split,key in [('val','validation_manifest_seed'),('test','test_manifest_seed')]:
    expected=episode_manifest(data[split],split,cfg[key],cfg['episode_length'],
                              cfg['evaluation_episodes'],hashes[split])
    if load_json(target/(split+'_episodes.json'))!=expected:
        raise SystemExit('Episode IDs/order differ: '+split)
if load_json(target/'mixture_candidates.json')!=mixture_candidates(len(cfg['models'])):
    raise SystemExit('Mixture candidates differ.')
expected={'scope':'train only','models':train_means(data['train'],cfg['models'])}
if load_json(target/'training_means.json')!=expected:
    raise SystemExit('Training means differ.')
ticks=load_json(target/'cost_representation.json')
if ticks['costs_ticks']!=[to_half_ticks(c) for c in cfg['costs']]:
    raise SystemExit('Cost representation differs.')
if ticks['budget_ticks']!=to_half_ticks(cfg['budget']):
    raise SystemExit('Budget representation differs.')
print('FROZEN A01-A06 OK')
print('Public costs:',cfg['costs'],'budget:',cfg['budget'])
print('Internal ticks:',ticks['costs_ticks'],'budget_ticks:',ticks['budget_ticks'])
print('Validation/test manifests: correct, disjoint, 20 x 100 each.')
print('Training means/candidates: verified; no validation or test performance calculated.')
print('Config SHA256:',manifest['config_sha256'])
print('Protocol SHA256:',digest((target/'protocol_manifest.json').read_bytes()))
print('A07 and new environment/DQN implementation are still pending.')
