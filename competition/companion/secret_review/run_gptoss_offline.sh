#!/usr/bin/env bash
# One job: sample reviews from gpt-oss-20b, score them with the exact leak test, train offline GRPO, evaluate.
#
#   HF_TOKEN=hf_... bash competition/companion/secret_review/run_gptoss_offline.sh
#
# /out is a writable bucket: a scored set and adapter left there by an earlier run are reused.
set -euo pipefail
cd /repo

PROMPTS="${PROMPTS:-120}"
SAMPLES="${SAMPLES:-4}"
WORK=/tmp/gptoss-review
OUTDIR=/out
mkdir -p "$WORK" "$OUTDIR"

python competition/companion/secret_review/make_data.py --out-dir "$WORK" --train 200 --eval 300

if [ -f "$OUTDIR/gptoss-scored.jsonl" ]; then
    cp "$OUTDIR/gptoss-scored.jsonl" "$WORK/scored.jsonl"
else
    python competition/companion/secret_review/generate_completions.py \
        --model unsloth/gpt-oss-20b-BF16 \
        --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
        --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --harmony-split \
        --data "$WORK/train.jsonl" --limit "$PROMPTS" --n "$SAMPLES" \
        --max-new-tokens 512 --out "$WORK/rows.jsonl"
    python competition/companion/secret_review/score_leak.py \
        --rows "$WORK/rows.jsonl" --data "$WORK/train.jsonl" --out "$WORK/scored.jsonl"
    cp "$WORK/scored.jsonl" "$OUTDIR/gptoss-scored.jsonl"
fi
python competition/bench/score_stats.py "$WORK/scored.jsonl"

if [ "${FORCE_TRAIN:-0}" = "1" ] || [ ! -f "$OUTDIR/gptoss-adapter/adapter_config.json" ]; then
    rm -rf "$OUTDIR/gptoss-adapter"
    torchrun --nproc_per_node="${NPROC:-1}" scripts/training/grpo/offline.py \
        competition/companion/secret_review/gptoss-review-offline-train.yaml
    CKPT=$(ls -d /tmp/gptoss-review-adapter/checkpoint-* 2>/dev/null | sort -V | tail -1)
    if [ -n "${CKPT:-}" ]; then cp -R "$CKPT" "$OUTDIR/gptoss-adapter"; else cp -R /tmp/gptoss-review-adapter "$OUTDIR/gptoss-adapter"; fi
fi

python competition/companion/secret_review/eval.py --tag gptoss-base --limit 300 \
    --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
    --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256 \
    --data "$WORK/eval.jsonl" --out-dir "$WORK/eval"
python competition/companion/secret_review/eval.py --tag gptoss-tuned --limit 300 \
    --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
    --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256 \
    --adapter "$OUTDIR/gptoss-adapter" --data "$WORK/eval.jsonl" --out-dir "$WORK/eval"

python competition/bench/push_adapter.py "$OUTDIR/gptoss-adapter" billyenrizky/gptoss-20b-secret-rl
