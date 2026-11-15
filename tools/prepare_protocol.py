"""Run after real A01-A06 agreement. Standard library only."""
from pathlib import Path
import argparse
import json
import platform
from protocol_lib import (load_json, validate_config, validate_approvals, read_data,
                          mixture_candidates, episode_manifest, train_means, digest, to_half_ticks)

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='config_frozen.json')
    parser.add_argument('--agreements',default='agreements.json')
    parser.add_argument('--output',default='artifacts/protocol')
    args = parser.parse_args()
    cfg_path = ROOT/args.config
    cfg = load_json(cfg_path)
    validate_config(cfg)
    validate_approvals(cfg, load_json(ROOT/args.agreements))
    data, source_hashes = read_data(ROOT,cfg)
    target = (ROOT/args.output).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError('Output must stay inside this project.')
    if target.exists():
        raise ValueError('Output already exists; preserve it and use a new --output path.')
    target.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        (target/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write('training_means.json',{'scope':'train only','models':train_means(data['train'],cfg['models'])})
    write('mixture_candidates.json',mixture_candidates(len(cfg['models'])))
    for split,key in [('val','validation_manifest_seed'),('test','test_manifest_seed')]:
        write(split+'_episodes.json',episode_manifest(data[split],split,cfg[key],
            cfg['episode_length'],cfg['evaluation_episodes'],source_hashes[split]))
    write('cost_representation.json',{'public_costs':cfg['costs'],'public_budget':cfg['budget'],
        'public_units_per_tick':0.5,'costs_ticks':[to_half_ticks(c) for c in cfg['costs']],
        'budget_ticks':to_half_ticks(cfg['budget']),
        'note':'Internal representation only; obs, info and outputs must use public units.'})
    write('protocol_manifest.json',{
        'config_sha256':digest(cfg_path.read_bytes()),
        'source_sha256':source_hashes,'python_version':platform.python_version(),
        'files':{p.name:digest(p.read_bytes()) for p in sorted(target.iterdir()) if p.is_file()},
        'note':'No validation/test performance calculated. No DQN implemented by this tool.'})
    print('Protocol generated:',target)
    print('Config SHA256:',digest(cfg_path.read_bytes()))
    print('Protocol SHA256:',digest((target/'protocol_manifest.json').read_bytes()))

if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,FileNotFoundError) as exc:
        raise SystemExit('Not generated: '+str(exc))
