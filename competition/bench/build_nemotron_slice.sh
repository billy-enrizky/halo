#!/usr/bin/env bash
# Build the Nemotron-tokenized FineWeb slice on a CPU job: datatrove needs only the tokenizer.
set -euo pipefail
cd /repo

python -m venv /tmp/dv
/tmp/dv/bin/pip install --quiet datatrove tokenizers transformers sentencepiece protobuf pyarrow huggingface_hub
/tmp/dv/bin/python competition/bench/build_token_slice.py \
    --tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --out /tmp/tokens --docs 1400
mkdir -p /mnt/halo/nemotron-fineweb-1048576
cp /tmp/tokens/* /mnt/halo/nemotron-fineweb-1048576/
ls -la /mnt/halo/nemotron-fineweb-1048576
