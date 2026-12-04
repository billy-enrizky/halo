#!/usr/bin/env bash
# End-to-end probe for the Mistral 4 entry: convert the checkpoint, build a 1M-token slice, then run one step on
# each side of the fused-head patch and report the step times. Everything is written under /tmp.
set -euo pipefail
cd /repo

BASE=e4048dd7cbbfbc71dacf58281fa0f9063675af9f

if [ -f /out/mistral-bf16/model.safetensors.index.json ]; then
    cp -R /out/mistral-bf16 /tmp/mistral-bf16
else
    python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("mistralai/Mistral-Small-4-119B-2603",
                  allow_patterns=["model-*.safetensors", "*.json", "*.txt", "*.model"],
                  local_dir="/tmp/mistral-fp8")
PY
    python scripts/before_training/convert_mistral4_bf16.py \
        --model_id mistralai/Mistral-Small-4-119B-2603 --output_dir /tmp/mistral-bf16
    cp -R /tmp/mistral-bf16 /out/mistral-bf16
fi

python competition/bench/compare_muse.py --base "$BASE" --seq 8192 --repeats 1 --steps 1 --nproc 8 \
    --attn sdpa --config examples/sft/mistral4/mistral4-fineweb-lora-ep8.yaml \
    --data competition/data/mistral-fineweb-1048576 --data-rel competition/data/mistral-fineweb-1048576 \
    --work-root /tmp/mistral-probe --out /out/mistral-probe.json || true
cat /out/mistral-probe.json || true
echo "=== launch logs"
for f in /tmp/mistral-probe/logs/*.log; do
    echo "--- $f"
    grep -nE "Traceback|Error|error:|Exception|raise " -A 12 "$f" | head -70 || true
done
