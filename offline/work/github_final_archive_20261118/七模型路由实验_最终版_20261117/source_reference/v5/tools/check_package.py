"""Check immutable package and data; does not run training."""
from pathlib import Path
import argparse
from protocol_lib import load_json, digest, validate_config, read_data, validate_approvals

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--strict',action='store_true',help='Also check initial editable agreements.json')
args=parser.parse_args()
manifest=load_json(ROOT/'文件校验清单.json')
checked=0
for name,expected in manifest['files'].items():
    if name=='agreements.json' and not args.strict:
        continue
    path=ROOT/name
    if not path.is_file() or digest(path.read_bytes())!=expected:
        raise SystemExit('Package mismatch: '+name)
    checked+=1
cfg=load_json(ROOT/'config_frozen.json')
validate_config(cfg)
validate_approvals(cfg,load_json(ROOT/'agreements.json'))
data,_=read_data(ROOT,cfg)
print('Package hashes OK:',checked)
print('Data rows:',{k:len(v) for k,v in data.items()})
print('Models / actions / state:',len(cfg['models']),cfg['action_dim'],cfg['state_dim'])
print('Editable agreements skipped unless --strict. Extra implementation/results files are not initial package files.')
print('This check does NOT mean the new environment or DQN has been implemented/tested.')
