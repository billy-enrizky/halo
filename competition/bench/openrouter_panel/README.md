# OpenRouter three-model judge panel

Cross-platform replication of the Baseten panel in `competition/bench/baseten_judge/`. Same three model families,
same 300 published replies, same deterministic labels, served through OpenRouter. The result is in
`competition/results/openrouter-judge-panel.md` and `.json`.

## What it needs

- `OPENROUTER_API_KEY`, either in the environment or in the file named by `BASETEN_ENV_FILE` (default `/tmp/halo-env`).
- The 300 saved replies: `huggingface-cli download billyenrizky/baseten-secret-review-replies replies.jsonl
  --repo-type dataset --local-dir competition/bench/openrouter_panel`, then rename to `baseten-replies.jsonl`.
- The 300 held-out diffs: `python competition/companion/secret_review/make_data.py`.

## Run

```bash
python competition/bench/openrouter_panel/rescore.py
python competition/bench/openrouter_panel/judge.py pilot
python competition/bench/openrouter_panel/judge.py full
python competition/bench/openrouter_panel/aggregate.py
```

The full panel is 900 calls at about $0.44. `judge.py` refuses to spend past $2.95. Overrides: `OPENROUTER_PANEL_ROOT`,
`BASETEN_REPLIES`, `SECRET_REVIEW_EVAL`, `BASETEN_ENV_FILE`.

## Platform note

OpenRouter's default request shape lets these models spend hidden reasoning tokens against `max_tokens`; the first
pilot had 6 of 9 calls exhaust the 200-token budget before emitting JSON. The full run sends
`reasoning.enabled=false`, which all three models support, so every call returns the 200-token audit answer.
