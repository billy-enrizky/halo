#!/usr/bin/env bash
# Settle the recorded Mistral blocker: does the 119B FP8 checkpoint fit and convert on a job's disk.
#
#   bash competition/bench/probe_mistral_convert.sh
#
# The earlier note said the conversion needs 222 GiB on a 450 GiB disk. A Hugging Face job reports 27 TiB free,
# so the disk half of that blocker is wrong; this measures the other half, the actual conversion.
set -euo pipefail
cd /repo

df -h /tmp | tail -1
python - <<'PY'
import time
from huggingface_hub import snapshot_download
start = time.time()
path = snapshot_download(
    "mistralai/Mistral-Small-4-119B-2603",
    allow_patterns=["model-*.safetensors", "*.json", "*.txt", "*.model"],
    local_dir="/tmp/mistral-fp8",
)
print({"downloaded": path, "seconds": round(time.time() - start, 1)})
PY
du -sh /tmp/mistral-fp8

python scripts/before_training/convert_mistral4_bf16.py \
    --model_id mistralai/Mistral-Small-4-119B-2603 \
    --output_dir /tmp/mistral-bf16

du -sh /tmp/mistral-bf16
df -h /tmp | tail -1
