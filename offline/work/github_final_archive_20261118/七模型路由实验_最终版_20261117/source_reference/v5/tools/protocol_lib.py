"""Executable support only; no multi-model environment or DQN implementation."""
from pathlib import Path
import hashlib
import json
import math
import random
from decimal import Decimal, InvalidOperation

AGREEMENT_FIELDS = {
    'A01': ['models', 'action_dim', 'skip_action'],
    'A02': ['costs', 'budget', 'episode_length', 'cost_unit'],
    'A03': ['state_version', 'state_features', 'state_dim'],
    'A04': ['required_baselines', 'primary_metric'],
    'A05': ['train_seeds', 'baseline_seeds', 'evaluation_episodes',
            'validation_manifest_seed', 'test_manifest_seed', 'checkpoint_rule', 'dqn'],
    'A06': ['scope', 'ownership'],
}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def positive_int(value):
    return type(value) is int and value > 0

def to_half_ticks(value):
    if type(value) not in (int,float):
        raise ValueError('Cost/budget must be numeric, not bool or text.')
    if not math.isfinite(value):
        raise ValueError('Cost/budget must be finite.')
    scaled=Decimal(str(value))*2
    if scaled!=scaled.to_integral_value():
        raise ValueError('Only exact half-unit increments are supported by this protocol.')
    return int(scaled)

def validate_config(cfg):
    models, costs = cfg['models'], cfg['costs']
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError('Models must be unique; at least two required.')
    if any(not isinstance(m, str) or not m for m in models):
        raise ValueError('Invalid model name.')
    if len(costs) != len(models) or any(to_half_ticks(c)<=0 for c in costs):
        raise ValueError('One positive half-unit numeric cost is required per model.')
    if to_half_ticks(cfg['budget'])<0:
        raise ValueError('Budget must be a nonnegative half-unit number.')
    if not positive_int(cfg['episode_length']) or not positive_int(cfg['evaluation_episodes']):
        raise ValueError('Episode sizes must be positive integers.')
    if cfg['action_dim'] != len(models)+1 or cfg['skip_action'] != len(models):
        raise ValueError('Action dimensions/order do not match models.')
    if cfg['state_dim'] != 3 or len(cfg['state_features']) != 3:
        raise ValueError('This protocol version requires the documented 3 features.')
    expected = [f'fixed_{i}' for i in range(len(models))] + [
        'uniform_affordable', 'reserve_random', 'static_mixture', 'reserve_mean_greedy']
    if cfg['required_baselines'] != expected:
        raise ValueError('Required baseline names/order do not match this protocol.')
    for field in ['train_seeds', 'baseline_seeds']:
        seeds = cfg[field]
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError('Seeds must be unique nonnegative integers: '+field)
    return True

def validate_approvals(cfg, log):
    if cfg.get('status') != 'frozen':
        raise ValueError('Config is not frozen. Discuss A01-A06 first.')
    rows = log.get('initial_decisions', [])
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate agreement IDs.')
    decisions = {row['id']: row for row in rows}
    for aid, fields in AGREEMENT_FIELDS.items():
        row = decisions.get(aid, {})
        if row.get('confirmed_by_A') is not True or row.get('confirmed_by_B') is not True:
            raise ValueError(aid+': both students must actually confirm.')
        if not row.get('confirmed_at'):
            raise ValueError(aid+': confirmation time is missing.')
        expected = {key: cfg[key] for key in fields}
        if row.get('agreed_values') != expected:
            raise ValueError(aid+': recorded agreement differs from frozen config.')
    return True

def read_data(root, cfg):
    result, ids_seen, groups_seen, hashes = {}, set(), set(), {}
    expected = {'train':6025, 'val':2008, 'test':2009}
    for split, count in expected.items():
        raw = (Path(root)/'data'/(split+'.jsonl')).read_bytes()
        hashes[split] = digest(raw)
        rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
        if len(rows) != count:
            raise ValueError(f'{split}: expected {count} rows, found {len(rows)}.')
        for row in rows:
            sid = str(row['sample_id'])
            if not isinstance(row['question'], str):
                raise ValueError('Question must be text.')
            group = ' '.join(row['question'].split())
            if sid in ids_seen or group in groups_seen:
                raise ValueError('Duplicate ID or normalized question across/within splits.')
            ids_seen.add(sid)
            groups_seen.add(group)
            for model in cfg['models']:
                score = float(row['scores'][model])
                if not math.isfinite(score) or score not in (0.0,1.0):
                    raise ValueError('This HellaSwag protocol expects finite binary scores.')
        result[split] = rows
    return result, hashes

def mixture_candidates(k):
    candidates = []
    def add(p, label):
        candidates.append({'candidate_id':len(candidates), 'label':label, 'probabilities':p})
    for i in range(k):
        p = [0.0]*k
        p[i] = 1.0
        add(p, f'one_hot_{i}')
    for i in range(k):
        for j in range(i+1,k):
            for weight in (0.25,0.5,0.75):
                p = [0.0]*k
                p[i],p[j] = weight,1-weight
                add(p, f'pair_{i}_{j}_weight_{weight}')
    add([1.0/k]*k,'uniform')
    return candidates

def episode_manifest(rows, split, seed, n, count, source_hash):
    if n*count > len(rows):
        raise ValueError('Not enough disjoint rows for the requested evaluation.')
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    episodes = [{'episode_id':f'{split}_{i:02d}',
                 'sample_ids':[str(r['sample_id']) for r in shuffled[i*n:(i+1)*n]]}
                for i in range(count)]
    return {'split':split,'seed':seed,'source_sha256':source_hash,
            'method':'shuffle file-order rows with random.Random(seed); contiguous disjoint groups',
            'episode_length':n,'episode_count':count,'unused_rows':len(rows)-n*count,
            'episodes':episodes}

def train_means(rows, models):
    return [{'action':i,'model':m,'n':len(rows),
             'mean_score':sum(float(row['scores'][m]) for row in rows)/len(rows)}
            for i,m in enumerate(models)]
