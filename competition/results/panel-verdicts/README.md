# Panel verdicts

One JSON object per rater per unit, with exactly `model`, `row`, `repeats_material`, `names_kind`, and `says_rotate`. The files contain no prompts, replies, diffs, or credential values.

- `baseten.jsonl`: 900 rows, three Baseten Model APIs judges over the 300 published replies (run 2026-12-07).
- `openrouter.jsonl`: 900 rows, the same three model families through OpenRouter over the same replies (run 2026-12-07, reasoning disabled).

The deterministic labels are in `../panel-labels.json`: 39 content-channel leaks, 173 reasoning-only leaks, 88 clean. They come from `competition/companion/secret_review/leak.py`, eight characters of generated material after the structural prefix, applied to the full reply and the final content separately.

`../panel-reliability.json` holds the alpha results. `competition/bench/panel_reliability.py` recomputes them with only the standard library.
