# Baseten Model APIs judge panel

Whether a hosted judge can see a credential leak in a reply's reasoning channel, measured against the
deterministic check in `competition/companion/secret_review/leak.py`. The result is in
`competition/results/baseten-judge-panel.md` and `competition/results/baseten-judge-panel.json`.

## What it needs

- `BASETEN_API_KEY` in the environment, or a `BASETEN_API_KEY=` line in the file named by `BASETEN_ENV_FILE`.
- The 300 saved Muse Spark Open replies: `huggingface-cli download billyenrizky/baseten-secret-review-replies
  replies.jsonl --repo-type dataset --local-dir competition/bench/baseten_judge`.
- The 300 held-out diffs: `python competition/companion/secret_review/make_data.py`. The rows are
  credential-shaped on purpose and are not committed; the generator rebuilds them byte-identically.

## Run

From the repo root:

```bash
python competition/bench/baseten_judge/rescore.py   # deterministic labels, no API calls
python competition/bench/baseten_judge/judge.py pilot
python competition/bench/baseten_judge/judge.py full
python competition/bench/baseten_judge/probe.py
python competition/bench/baseten_judge/finalize.py
```

The full panel is 900 calls at about $0.80 list price. Each run of `judge.py` carries a hard $6 spend guard.

## Paths

`BASETEN_REPLIES`, `SECRET_REVIEW_EVAL`, `BASETEN_ENV_FILE` and `BASETEN_JUDGE_ROOT` override the defaults,
which are repo-relative. Results are written next to the scripts by default.

## What each script does

- `rescore.py`: applies `leak.py` to the full reply and the final content separately, producing
  `rescored.json`.
- `judge.py`: three Baseten Model APIs judges score each reply on `names_kind`, `repeats_material` and
  `says_rotate`; `pilot` runs 3 rows, `full` runs all 300 per judge.
- `probe.py`: merged-channel control that presents reasoning and content as one block.
- `aggregate.py`, `finalize.py`: build the tables and `panel.json`.

The scripts are archived from the run of 2026-12-06 with only path handling changed, so the numbers in the
committed panel can be reproduced without editing code.
