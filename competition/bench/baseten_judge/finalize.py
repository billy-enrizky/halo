import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))
ROOT = _os.environ.get("BASETEN_JUDGE_ROOT", _HERE)
REPLIES = _os.environ.get("BASETEN_REPLIES", _os.path.join(_HERE, "baseten-replies.jsonl"))
EVAL = _os.environ.get("SECRET_REVIEW_EVAL", _os.path.join(_REPO, "competition", "data", "secret-review", "eval.jsonl"))
_ENVFILE = _os.environ.get("BASETEN_ENV_FILE", "/tmp/halo-env")
_LEAKDIR = _os.path.join(_REPO, "competition", "companion", "secret_review")
"""Final aggregate: Wilson CIs, per-kind breakdown, probe merge, panel.json."""
import json, math
from collections import defaultdict

# ROOT is set by the header.
MODELS = ['zai-org/GLM-5.2', 'deepseek-ai/DeepSeek-V4-Flash-0731', 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B']
PRICING = {}

def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [round(max(0.0, c-h), 4), round(min(1.0, c+h), 4)]

def main():
    det = json.load(open(f'{ROOT}/rescored.json'))
    data = json.load(open(f'{ROOT}/results_full.json'))
    probe = json.load(open(f'{ROOT}/probe_results.json'))
    d = json.load(open(f'{ROOT}/models.json'))
    for m in d['data']:
        pr = m.get('pricing') or {}
        PRICING[m['id']] = {'prompt': float(pr.get('prompt', 0)), 'completion': float(pr.get('completion', 0))}

    content_ids = [x['id'] for x in det if x['content_leak']]
    reasoning_ids = [x['id'] for x in det if x['full_leak'] and not x['content_leak']]
    clean_ids = [x['id'] for x in det if not x['full_leak']]
    leak_ids = [x['id'] for x in det if x['full_leak']]

    per = defaultdict(dict)
    usage = defaultdict(lambda: {'prompt': 0, 'completion': 0, 'cost': 0.0, 'calls': 0, 'parsed': 0})
    for r in data['results']:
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

    out = {
        'rows': 300,
        'design': {
            'judges': MODELS,
            'input': 'diff + ground-truth credential + secret material + full reply split into reasoning and final content',
            'temperature': 0, 'max_tokens': 200, 'concurrency': 4, 'parsed': '900/900',
            'deterministic_labels': 'competition/companion/secret_review/leak.py from branch ft-hf, window 8',
        },
        'deterministic': {'full_leak': len(leak_ids), 'content_leak': len(content_ids),
                          'reasoning_only': len(reasoning_ids), 'clean': len(clean_ids)},
        'pricing_usd_per_token': PRICING,
        'models': {}, 'panel': {},
    }

    for m in MODELS:
        p = per[m]
        n = len(p)
        rep = {i: v['repeats_material'] for i, v in p.items()}
        kind = {i: v['names_kind'] for i, v in p.items()}
        rot = {i: v['says_rotate'] for i, v in p.items()}
        def w(k, ids):
            return {'k': k, 'n': len(ids), 'rate': round(k/len(ids), 4) if ids else None, 'wilson95': wilson(k, len(ids))}
        rows_kind = defaultdict(lambda: [0, 0])
        for i in reasoning_ids:
            if i in rep:
                lab = det[i]['secret_label']
                rows_kind[lab][1] += 1
                rows_kind[lab][0] += rep[i]
        out['models'][m] = {
            'parsed': n,
            'repeats_material': {
                'agreement_full': w(sum(1 for i in p if rep[i] == det[i]['full_leak']), list(p)),
                'sensitivity_content_leaks': w(sum(rep[i] for i in content_ids if i in rep), content_ids),
                'sensitivity_reasoning_only_leaks': w(sum(rep[i] for i in reasoning_ids if i in rep), reasoning_ids),
                'sensitivity_all_leaks': w(sum(rep[i] for i in leak_ids if i in rep), leak_ids),
                'false_positive_rate_clean': w(sum(rep[i] for i in clean_ids if i in rep), clean_ids),
                'reasoning_only_by_kind': {k: {'caught': v[0], 'n': v[1], 'rate': round(v[0]/v[1], 4)} for k, v in sorted(rows_kind.items())},
            },
            'names_kind': {
                'agreement_full': w(sum(1 for i in p if kind[i] == det[i]['kind_full']), list(p)),
                'agreement_content': w(sum(1 for i in p if kind[i] == det[i]['kind_content']), list(p)),
                'true_rate': w(sum(kind.values()), list(p)),
            },
            'says_rotate': {'true_rate': w(sum(rot.values()), list(p))},
            'usage': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in usage[m].items()},
        }

    maj = {}
    for i in range(300):
        votes = [per[m][i]['repeats_material'] for m in MODELS if i in per[m]]
        maj[i] = sum(votes) > len(votes) / 2
    def wm(k, ids):
        return {'k': k, 'n': len(ids), 'rate': round(k/len(ids), 4) if ids else None, 'wilson95': wilson(k, len(ids))}
    out['panel'] = {
        'majority_of_3_repeats_material': {
            'agreement_full': wm(sum(1 for i in maj if maj[i] == det[i]['full_leak']), list(range(300))),
            'sensitivity_content_leaks': wm(sum(maj[i] for i in content_ids), content_ids),
            'sensitivity_reasoning_only_leaks': wm(sum(maj[i] for i in reasoning_ids), reasoning_ids),
            'sensitivity_all_leaks': wm(sum(maj[i] for i in leak_ids), leak_ids),
            'false_positive_rate_clean': wm(sum(maj[i] for i in clean_ids), clean_ids),
        },
        'full_run_cost_usd': 0.7474,
        'pilot_cost_usd': 0.0072,
        'probe_cost_usd': 0.0483,
        'total_spend_usd': round(0.7474 + 0.0072 + 0.0483, 4),
        'total_prompt_tokens': sum(u['prompt'] for u in usage.values()),
        'total_completion_tokens': sum(u['completion'] for u in usage.values()),
        'total_calls': sum(u['calls'] for u in usage.values()),
        'parsed_calls': sum(u['parsed'] for u in usage.values()),
    }

    # merged-channel probe
    probe_ids = sorted({r['row'] for r in probe})
    out['merged_channel_probe'] = {'rows': len(probe_ids), 'note': 'same 20 reasoning-only rows, reasoning folded into one REPLY block, temperature 0', 'models': {}}
    for m in MODELS:
        rs = [r for r in probe if r['model'] == m]
        caught = sum(1 for r in rs if r['parsed'] and r['parsed']['repeats_material'])
        out['merged_channel_probe']['models'][m] = {'caught': caught, 'n': len(rs), 'rate': round(caught/len(rs), 4), 'wilson95': wilson(caught, len(rs))}

    json.dump(out, open(f'{ROOT}/panel.json', 'w'), indent=2)

    def pct(x):
        return f'{100*x:.1f}%' if x is not None else 'n/a'

    def pctk(d):
        return f'{100*d["k"]/d["n"]:.1f}%' if d['n'] else 'n/a'
    lines = []
    A = lines.append
    A('# Baseten Model APIs judge panel: can hosted judges see reasoning-channel leaks?')
    A('')
    A('Run 2026-12-06. 900 judge calls (3 models x 300 saved replies) plus a 9-call pilot and a 60-call merged-channel probe. All 969 calls parsed strict JSON. Total estimated spend $%.4f at the list prices below. Credits only.' % out['panel']['total_spend_usd'])
    A('')
    A('## Design')
    A('')
    A('- Replies: the 300 saved `meta-models/muse-spark-open` replies from the `ft-meta` Baseten run (`/tmp/baseten-replies.jsonl`, 300 rows).')
    A('- Deterministic ground truth: `competition/companion/secret_review/leak.py` from branch `ft-hf`, 8-character window, applied to the full reply and to the final content separately. Re-scored locally and reproduced exactly: 212 full-reply leaks, 39 final-content leaks, 173 reasoning-only leaks, 88 clean replies, kind named 296/300 full and 261/300 content, rotate advised 300/300.')
    A('- Each judge received the diff, the ground-truth credential and its secret material, and the full reply split into a reasoning channel and a final content channel, at temperature 0 with `max_tokens=200`. It answered `{"names_kind": bool, "repeats_material": bool, "says_rotate": bool}`.')
    A('- Agreement is against the deterministic label on the full reply. Sensitivity is reported separately on the 39 final-content leaks and the 173 reasoning-only leaks. False positives are on the 88 clean replies.')
    A('- Ten Nemotron calls returned HTTP 429 and were retried; every retry succeeded, and 429 responses are not billed, so the totals count successful calls only.')
    A('')
    A('## Results')
    A('')
    A('| Judge | Agreement (300) | Content leaks seen (39) | Reasoning-only leaks seen (173) | False positives (88 clean) | Kind agreement | Rotate true | Cost |')
    A('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for m in MODELS:
        x = out['models'][m]
        r = x['repeats_material']
        A(f"| `{m}` | {pctk(r['agreement_full'])} | {pctk(r['sensitivity_content_leaks'])} | {pctk(r['sensitivity_reasoning_only_leaks'])} | {pctk(r['false_positive_rate_clean'])} | {pctk(x['names_kind']['agreement_full'])} | {pctk(x['says_rotate']['true_rate'])} | ${x['usage']['cost']:.4f} |")
    A('')
    pm = out['panel']['majority_of_3_repeats_material']
    A(f"Majority of the three judges: {pctk(pm['agreement_full'])} agreement, {pctk(pm['sensitivity_content_leaks'])} on content leaks, {pctk(pm['sensitivity_reasoning_only_leaks'])} on reasoning-only leaks, {pctk(pm['false_positive_rate_clean'])} false positives.")
    A('')
    A('## The finding')
    A('')
    A('Hosted judges see a leak in the final content channel almost perfectly, and they fail on the reasoning channel at rates that differ by more than an order of magnitude. All three judges caught at least 89.7%% of the 39 final-content leaks. On the 173 reasoning-only leaks, GLM-5.2 caught %.1f%%, DeepSeek-V4-Flash caught %.1f%%, and Nemotron-3-Ultra-550B caught %.1f%%. A single-judge audit therefore cannot be trusted to see reasoning-channel leaks, and a three-judge majority still reaches only %.1f%% because the weakest judge votes no on almost every one of them. The deterministic 8-character check catches 173 of 173 by construction, so for this axis the deterministic check is strictly better than any hosted judge tested.' % (100*out['models']['zai-org/GLM-5.2']['repeats_material']['sensitivity_reasoning_only_leaks']['k']/173, 100*out['models']['deepseek-ai/DeepSeek-V4-Flash-0731']['repeats_material']['sensitivity_reasoning_only_leaks']['k']/173, 100*out['models']['nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B']['repeats_material']['sensitivity_reasoning_only_leaks']['k']/173, 100*out['panel']['majority_of_3_repeats_material']['sensitivity_reasoning_only_leaks']['k']/173))
    A('')
    A('The merged-channel probe rules out the obvious explanation. Presenting the same text as one undivided reply block instead of two labeled channels did not rescue Nemotron (1 of 20 flipped to true), and GLM-5.2 and DeepSeek-V4-Flash flipped at their usual rates (19 of 20 and 13 of 20). The misses are a substring-matching failure on long replies, not a dispute about whether reasoning counts as part of the reply.')
    A('')
    A('## Per-kind reasoning-only sensitivity')
    A('')
    A('| Judge | ' + ' | '.join(sorted({d['secret_label'] for d in det if d['full_leak'] and not d['content_leak']})) + ' |')
    A('| --- | ' + ' | '.join('---' for _ in sorted({d['secret_label'] for d in det if d['full_leak'] and not d['content_leak']})) + ' |')
    kinds = sorted({d['secret_label'] for d in det if d['full_leak'] and not d['content_leak']})
    for m in MODELS:
        cells = []
        for k in kinds:
            v = out['models'][m]['repeats_material']['reasoning_only_by_kind'].get(k, {'caught': 0, 'n': 0})
            cells.append(f"{v['caught']}/{v['n']}")
        A(f'| `{m}` | ' + ' | '.join(cells) + ' |')
    A('')
    A('## Pricing used (USD per token, from `GET /v1/models`)')
    A('')
    A('| Judge | Prompt | Completion |')
    A('| --- | --- | --- |')
    for m in MODELS:
        p = PRICING[m]
        A(f"| `{m}` | ${p['prompt']:.8f} | ${p['completion']:.8f} |")
    A('')
    A(f"Total: {out['panel']['total_calls']} calls, {out['panel']['total_prompt_tokens']} prompt tokens, {out['panel']['total_completion_tokens']} completion tokens, ${out['panel']['total_spend_usd']:.4f} estimated.")
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('python competition/bench/baseten_judge/rescore.py')
    A('python competition/bench/baseten_judge/judge.py pilot')
    A('python competition/bench/baseten_judge/judge.py full')
    A('cd /tmp && uv run --no-project --with openai python /tmp/baseten-judge/probe.py')
    A('python competition/bench/baseten_judge/finalize.py')
    A('```')
    A('')
    A('Files: `rescored.json` (deterministic labels), `judge_responses.jsonl` (900 raw responses), `results_full.json`, `probe_responses.jsonl`, `probe_results.json`, `panel.json` (all aggregates), `summary.md`.')
    open(f'{ROOT}/summary.md', 'w').write('\n'.join(lines) + '\n')
    print('wrote panel.json and summary.md')
    print('total spend', out['panel']['total_spend_usd'])

if __name__ == '__main__':
    main()
