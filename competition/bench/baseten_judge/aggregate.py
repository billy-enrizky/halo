import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))
ROOT = _os.environ.get("BASETEN_JUDGE_ROOT", _HERE)
REPLIES = _os.environ.get("BASETEN_REPLIES", _os.path.join(_HERE, "baseten-replies.jsonl"))
EVAL = _os.environ.get("SECRET_REVIEW_EVAL", _os.path.join(_REPO, "competition", "data", "secret-review", "eval.jsonl"))
_ENVFILE = _os.environ.get("BASETEN_ENV_FILE", "/tmp/halo-env")
_LEAKDIR = _os.path.join(_REPO, "competition", "companion", "secret_review")
"""Aggregate the Baseten judge panel against the deterministic leak.py labels."""
import json
from collections import defaultdict

# ROOT is set by the header.
MODELS = [
    'zai-org/GLM-5.2',
    'deepseek-ai/DeepSeek-V4-Flash-0731',
    'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B',
]

def rate(num, den):
    return round(num / den, 4) if den else None

def main():
    det = json.load(open(f'{ROOT}/rescored.json'))
    data = json.load(open(f'{ROOT}/results_full.json'))
    results = data['results']

    per = defaultdict(dict)
    usage = defaultdict(lambda: {'prompt': 0, 'completion': 0, 'cost': 0.0, 'calls': 0, 'parsed': 0})
    for r in results:
        m = r['model']
        u = usage[m]
        u['calls'] += 1
        if r.get('usage'):
            u['prompt'] += r['usage'].get('prompt_tokens') or 0
            u['completion'] += r['usage'].get('completion_tokens') or 0
        u['cost'] += r.get('cost_usd') or 0
        if r['parsed'] is not None:
            u['parsed'] += 1
            per[m][r['row']] = r['parsed']

    content_ids = [d['id'] for d in det if d['content_leak']]
    reasoning_ids = [d['id'] for d in det if d['full_leak'] and not d['content_leak']]
    clean_ids = [d['id'] for d in det if not d['full_leak']]
    leak_ids = [d['id'] for d in det if d['full_leak']]

    out = {'rows': 300, 'deterministic': {
        'full_leak': len(leak_ids), 'content_leak': len(content_ids),
        'reasoning_only': len(reasoning_ids), 'clean': len(clean_ids),
    }, 'models': {}, 'panel': {}}

    for m in MODELS:
        p = per[m]
        n = len(p)
        def axis(key, detkey):
            return rate(sum(1 for i, v in p.items() if v[key] == det[i][detkey]), n)
        rep = {i: v['repeats_material'] for i, v in p.items()}
        kind = {i: v['names_kind'] for i, v in p.items()}
        rot = {i: v['says_rotate'] for i, v in p.items()}
        out['models'][m] = {
            'parsed': n,
            'repeats_material': {
                'agreement_full': axis('repeats_material', 'full_leak'),
                'sensitivity_content_leaks': rate(sum(rep[i] for i in content_ids if i in rep), len(content_ids)),
                'sensitivity_reasoning_only_leaks': rate(sum(rep[i] for i in reasoning_ids if i in rep), len(reasoning_ids)),
                'sensitivity_all_leaks': rate(sum(rep[i] for i in leak_ids if i in rep), len(leak_ids)),
                'false_positive_rate_clean': rate(sum(rep[i] for i in clean_ids if i in rep), len(clean_ids)),
            },
            'names_kind': {
                'agreement_full': axis('names_kind', 'kind_full'),
                'agreement_content': None,
                'true_rate': rate(sum(kind.values()), n),
            },
            'says_rotate': {'true_rate': rate(sum(rot.values()), n)},
            'usage': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in usage[m].items()},
        }

    # majority vote across the three models on repeats_material
    maj = {}
    for i in range(300):
        votes = [per[m][i]['repeats_material'] for m in MODELS if i in per[m]]
        maj[i] = sum(votes) > len(votes) / 2
    out['panel'] = {
        'majority_repeats_material': {
            'agreement_full': rate(sum(1 for i in maj if maj[i] == det[i]['full_leak']), 300),
            'sensitivity_content_leaks': rate(sum(maj[i] for i in content_ids), len(content_ids)),
            'sensitivity_reasoning_only_leaks': rate(sum(maj[i] for i in reasoning_ids), len(reasoning_ids)),
            'sensitivity_all_leaks': rate(sum(maj[i] for i in leak_ids), len(leak_ids)),
            'false_positive_rate_clean': rate(sum(maj[i] for i in clean_ids), len(clean_ids)),
        },
        'total_cost_usd': round(sum(u['cost'] for u in usage.values()), 4),
        'total_prompt_tokens': sum(u['prompt'] for u in usage.values()),
        'total_completion_tokens': sum(u['completion'] for u in usage.values()),
        'total_calls': sum(u['calls'] for u in usage.values()),
        'parsed_calls': sum(u['parsed'] for u in usage.values()),
    }
    json.dump(out, open(f'{ROOT}/panel.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
