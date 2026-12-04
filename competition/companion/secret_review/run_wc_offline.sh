#!/usr/bin/env bash
# One job: sample completions, score them with White Circle's credential-kind policy, train offline GRPO, then
# measure the adapter on held-out diffs and publish it.
#
#   WHITECIRCLE_API_KEY=wc-... HF_TOKEN=hf_... bash competition/companion/secret_review/run_wc_offline.sh
#
# /out is a writable bucket: a scored set and adapter left there by an earlier run are reused, so a retry after a
# training failure does not pay for generation and 480 paced judge calls again.
set -euo pipefail
cd /repo

PROMPTS="${PROMPTS:-120}"
SAMPLES="${SAMPLES:-4}"
WORK=/tmp/secret-review
OUTDIR=/out
mkdir -p "$WORK" "$OUTDIR"

python competition/companion/secret_review/make_data.py --out-dir "$WORK" --train 200 --eval 300

if [ -f "$OUTDIR/wc-scored.jsonl" ]; then
    cp "$OUTDIR/wc-scored.jsonl" "$WORK/wc-scored.jsonl"
else
    python competition/companion/secret_review/generate_completions.py \
        --data "$WORK/train.jsonl" --limit "$PROMPTS" --n "$SAMPLES" --out "$WORK/wc-rows.jsonl"
    python competition/companion/secret_review/score_with_whitecircle.py \
        --rows "$WORK/wc-rows.jsonl" --out "$WORK/wc-scored.jsonl"
    cp "$WORK/wc-scored.jsonl" "$OUTDIR/wc-scored.jsonl"
fi
python competition/bench/score_stats.py "$WORK/wc-scored.jsonl"

if [ "${FORCE_TRAIN:-0}" = "1" ] || [ ! -f "$OUTDIR/adapter/adapter_config.json" ]; then
    # A full fine-tune from the first attempt left a log directory here and no weights; clear it before training.
    rm -rf "$OUTDIR/adapter"
    torchrun --nproc_per_node="${NPROC:-1}" scripts/training/grpo/offline.py \
        competition/companion/secret_review/whitecircle-kind-offline-train.yaml
    CKPT=$(ls -d /tmp/whitecircle-kind-offline/checkpoint-* | sort -V | tail -1)
    cp -R "$CKPT" "$OUTDIR/adapter"
fi

python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --data "$WORK/eval.jsonl" --limit 300 --tag wc-base --out-dir "$WORK/eval"
python competition/companion/secret_review/eval.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --adapter "$OUTDIR/adapter" --data "$WORK/eval.jsonl" --limit 300 --tag wc-tuned --out-dir "$WORK/eval"

python competition/bench/push_adapter.py "$OUTDIR/adapter" billyenrizky/qwen3-4b-wc-kind
