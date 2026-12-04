#!/usr/bin/env bash
# Score the base model and the published White Circle adapter on held-out diffs, then push the adapter.
#
#   HF_TOKEN=hf_... bash competition/companion/secret_review/run_wc_eval.sh
set -euo pipefail
cd /repo
WORK=/tmp/secret-review
mkdir -p "$WORK"
python competition/companion/secret_review/make_data.py --out-dir "$WORK" --train 200 --eval 300
python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --data "$WORK/eval.jsonl" --limit 300 --tag wc-base --out-dir "$WORK/eval"
python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --adapter /out/adapter --data "$WORK/eval.jsonl" --limit 300 --tag wc-tuned --out-dir "$WORK/eval"
python competition/bench/push_adapter.py /out/adapter billyenrizky/qwen3-4b-wc-kind
