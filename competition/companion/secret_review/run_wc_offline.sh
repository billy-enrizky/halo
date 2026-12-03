#!/usr/bin/env bash
# One job: sample completions, score them with White Circle's credential-kind policy, train offline GRPO, then
# measure the adapter on held-out diffs and publish it.
#
#   WHITECIRCLE_API_KEY=wc-... HF_TOKEN=hf_... bash competition/companion/secret_review/run_wc_offline.sh
#
# Everything is written under /tmp because the repository mount is read-only. Scoring is serial: the API
# answers HTTP 200 with a rate-limit note instead of verdicts when it is called in parallel, and a row with a
# failed check is dropped, so a parallel pass silently shrinks the dataset.
set -euo pipefail
cd /repo

python competition/companion/secret_review/make_data.py --out-dir /tmp/secret-review --train 200 --eval 300
python competition/companion/secret_review/generate_completions.py \
    --data /tmp/secret-review/train.jsonl --limit 200 --n 4 \
    --out /tmp/secret-review/wc-rows.jsonl
python scripts/before_training/score_offline_grpo.py \
    competition/companion/secret_review/whitecircle-kind-offline.yaml \
    --input /tmp/secret-review/wc-rows.jsonl \
    --output /tmp/secret-review/wc-scored.jsonl
python competition/bench/score_stats.py /tmp/secret-review/wc-scored.jsonl
python competition/bench/scored_coverage.py \
    --rows /tmp/secret-review/wc-rows.jsonl \
    --scored /tmp/secret-review/wc-scored.jsonl

torchrun --nproc_per_node="${NPROC:-1}" scripts/training/grpo/offline.py \
    competition/companion/secret_review/whitecircle-kind-offline.yaml

python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --data /tmp/secret-review/eval.jsonl --limit 300 --tag wc-base --out-dir /tmp/secret-review/eval
python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --adapter /tmp/whitecircle-kind-offline \
    --data /tmp/secret-review/eval.jsonl --limit 300 --tag wc-tuned --out-dir /tmp/secret-review/eval

python competition/bench/push_adapter.py /tmp/whitecircle-kind-offline billyenrizky/qwen3-4b-wc-kind
