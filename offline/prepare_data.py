"""Reconstruct an isolated local working copy. Never publish this output."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import os
import shutil
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'restore'
DIGEST = 'ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d'


def check(data, expected, name):
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f'{name} SHA-256 mismatch: {got} (expected {expected}). '
                         'Check the source file and pinned dependencies. Do not use partial output.')
    return data


def write(root, name, data):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def recover_data(frame, info, out):
    scores = {}
    for name, plan in info['splits'].items():
        kind = plan['kind']
        models = plan['models']
        lines = []
        for sid in plan['ids']:
            raw = frame[sid]
            parts = ast.literal_eval(raw['prompt'])
            if not isinstance(parts, list) or len(parts) != 1:
                raise ValueError(sid)
            row = {'sample_id': sid}
            if kind == 'hellaswag':
                row['task'] = 'hellaswag'
                row['question'] = parts[0].strip()
                scores[sid] = row['scores'] = {m: float(raw[m]) for m in models}
                row['recorded_costs'] = {m: float(raw[m+'|total_cost']) for m in models}
            else:
                if kind == 'mmlu':
                    row['subject'] = sid.split('.val.')[0]
                row['question'] = parts[0]
                row['scores'] = {m: int(raw[m]) for m in models}
            separators = (',', ':') if kind == 'cross' else (', ', ': ')
            lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=separators)+'\n')
        data = check(''.join(lines).encode(), plan['sha256'], name)
        if kind == 'mmlu':
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
                z.writestr('questions_scored.jsonl', data)
                z.writestr('selection_audit.json', (RES / 'selection_audit.json').read_bytes())
            data = buf.getvalue()
        write(out, name, data)
        print('Verified', name, len(lines), flush=True)
    return scores


def recover_logs(scores, info, out):
    models = next(p['models'] for p in info['splits'].values() if p['kind'] == 'mmlu')
    for name, plan in info['logs'].items():
        b = (RES / plan['template']).read_bytes()
        if name.endswith('early_updates.json'):
            batch = iter(r for u in json.loads(b)['updates'] for r in u['batch'])

            def diagnostic(match):
                r = next(batch)
                a = r['action']
                value = scores[r['sample_id']][models[a]] if a < len(models) else 0.0
                return b'"reward": ' + str(value).encode()

            data = re.sub(rb'"reward": null', diagnostic, b)
        else:
            rows = []
            total = 0.0
            for line in b.splitlines(keepends=True):
                r = json.loads(line)
                if r['request_index'] == 0:
                    total = 0.0
                value = scores[r['sample_id']].get(r['model_id'], 0.0)
                total += value
                line = line.replace(b'"reward": null', b'"reward": ' + str(value).encode())
                rows.append(line.replace(b'"total_reward": null', b'"total_reward": ' + str(total).encode()))
            data = b''.join(rows)
        write(out, name, check(data, plan['sha256'], name))
    print('Verified', len(info['logs']), 'logs', flush=True)


def recover_predictors(info, out):
    """Recreate the omitted ordered TF-IDF vocabulary using the classroom training code.

    The archive checks the serialized bytes. Retain its numeric coefficients
    to avoid changes caused by BLAS rounding or process-local object IDs.
    Only use the locally fitted vocabulary segment after checking its digest.
    """
    import joblib
    a = out / info['classroom']
    sys.path[:0] = [str(a / p) for p in ('input_bundle/复习依据', 'input_bundle/runtime',
                                         'input_bundle/runtime/src', 'text_routing_tuned_test')]
    from run_validation import fit_predictors
    train = [json.loads(r) for r in (a / 'input_bundle/runtime/data/train.jsonl').read_bytes().splitlines()]
    cfg = json.loads((a / 'input_bundle/delivery/extension_config.proposed.json').read_bytes())
    buf = io.BytesIO()
    joblib.dump(fit_predictors(train, cfg), buf, compress=3)
    fitted = zlib.decompress(buf.getvalue())
    start = fitted.index(b'vocabulary_\x94}')
    end = fitted.index(b'length_scaler', start)
    vocab = check(fitted[start:end], info['vocab']['sha256'], 'TF-IDF vocabulary')
    numeric = zlib.decompress((RES / 'predictor_numeric.zlib').read_bytes())
    offset = info['vocab']['offset']
    data = zlib.compress(numeric[:offset] + vocab + numeric[offset:], 3)
    for name, digest in info['predictors'].items():
        write(out, name, check(data, digest, name))
    print('Verified', len(info['predictors']), 'predictor files', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='official routerbench_0shot.pkl')
    parser.add_argument('--output', required=True, type=Path, help='new folder outside Git and submission')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or out.is_relative_to(ROOT) or any((p/'.git').exists() for p in out.parents):
        parser.error('Use a new folder outside offline/ and any Git checkout.')
    raw = check(args.source.read_bytes(), DIGEST, 'RouterBench 0-shot')
    manifest = (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in manifest:
        digest, name = line.split('  ', 1)
        check((ROOT / name).read_bytes(), digest, name)
    info = json.loads((RES / 'index.json').read_bytes())
    sys.path.insert(0, str(ROOT / 'work'))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    from profile_routerbench import RestrictedFrameLoader
    df = RestrictedFrameLoader(io.BytesIO(raw)).load().set_index('sample_id')
    ids = [sid for p in info['splits'].values() for sid in p['ids']]
    columns = list(dict.fromkeys(['prompt'] + [m for p in info['splits'].values() for m in p['models']] +
                                 [m+'|total_cost' for p in info['splits'].values()
                                  if p['kind']=='hellaswag' for m in p['models']]))
    frame = df.loc[ids, columns].to_dict('index')
    del df, raw
    out.mkdir(parents=True, exist_ok=False)
    write(out, 'LOCAL_ONLY.txt', b'Contains reconstructed source data. Do not share or commit.\n')
    for line in manifest:
        _, name = line.split('  ', 1)
        write(out, name, (ROOT / name).read_bytes())
    shutil.copyfile(ROOT / 'SHA256SUMS.txt', out / 'SHA256SUMS.txt')
    write(out, info['classroom']+'/source_reference/v5/.gitignore',
          (RES / 'v5_gitignore.txt').read_bytes())
    scores = recover_data(frame, info, out)
    recover_logs(scores, info, out)
    recover_predictors(info, out)
    print('PASS | private copy ready:', out)


if __name__ == '__main__':
    main()
