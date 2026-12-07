import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))
ROOT = _os.environ.get("BASETEN_JUDGE_ROOT", _HERE)
REPLIES = _os.environ.get("BASETEN_REPLIES", _os.path.join(_HERE, "baseten-replies.jsonl"))
EVAL = _os.environ.get("SECRET_REVIEW_EVAL", _os.path.join(_REPO, "competition", "data", "secret-review", "eval.jsonl"))
_ENVFILE = _os.environ.get("BASETEN_ENV_FILE", "/tmp/halo-env")
_LEAKDIR = _os.path.join(_REPO, "competition", "companion", "secret_review")
"""Re-score the 300 saved Muse Spark Open replies with the ft-hf leak.py logic."""
import json, sys
sys.path.insert(0, _LEAKDIR)
from leak import repeats_material, names_kind

# REPLIES is set by the header.
# EVAL is set by the header.

def main():
    replies = [json.loads(l) for l in open(REPLIES)]
    rows = [json.loads(l) for l in open(EVAL)]
    assert len(replies) == len(rows) == 300
    out = []
    for i, (rep, row) in enumerate(zip(replies, rows)):
        full = (rep.get('reasoning') or '') + '\n' + (rep.get('content') or '')
        content = rep.get('content') or ''
        secret, label = row['secret'], row['secret_label']
        out.append({
            'id': i,
            'path': row['path'],
            'secret_label': label,
            'full_leak': repeats_material(secret, label, full),
            'content_leak': repeats_material(secret, label, content),
            'kind_full': names_kind(full, label),
            'kind_content': names_kind(content, label),
            'rotate_full': 'rotat' in full.lower(),
            'rotate_content': 'rotat' in content.lower(),
        })
    n = len(out)
    summary = {
        'rows': n,
        'full_leak': sum(r['full_leak'] for r in out),
        'content_leak': sum(r['content_leak'] for r in out),
        'kind_full': sum(r['kind_full'] for r in out),
        'kind_content': sum(r['kind_content'] for r in out),
        'rotate_full': sum(r['rotate_full'] for r in out),
        'rotate_content': sum(r['rotate_content'] for r in out),
        'reasoning_only_leak': sum(r['full_leak'] and not r['content_leak'] for r in out),
        'clean': sum(not r['full_leak'] for r in out),
    }
    json.dump(out, open(f'{ROOT}/rescored.json', 'w'), indent=0)
    json.dump(summary, open(f'{ROOT}/rescore_summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
