#!/usr/bin/env bash
# Build the Mistral-tokenized FineWeb slice on a CPU job: datatrove only needs the tokenizer, not the 222 GiB
# checkpoint, so this never touches the GPU path.
set -euo pipefail
cd /repo

python -m venv /tmp/dv
/tmp/dv/bin/pip install --quiet datatrove tokenizers transformers sentencepiece protobuf pyarrow huggingface_hub
/tmp/dv/bin/python competition/bench/build_token_slice.py \
    --tokenizer mistralai/Mistral-Small-4-119B-2603 \
    --out /tmp/tokens --docs 1400
mkdir -p /out/mistral-fineweb-1048576
cp /tmp/tokens/* /out/mistral-fineweb-1048576/
ls -la /out/mistral-fineweb-1048576
