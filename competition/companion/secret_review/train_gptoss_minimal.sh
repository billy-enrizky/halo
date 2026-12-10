#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$root"
python competition/companion/secret_review/make_data.py --out-dir /tmp/secret-review-base
mkdir -p competition/data/secret-review-minimal
python competition/companion/secret_review/add_reasoning.py \
  --source /tmp/secret-review-base/train.jsonl \
  --out competition/data/secret-review-minimal/train.jsonl \
  --field thinking --style minimal
torchrun --nproc_per_node=2 scripts/training/sft.py \
  competition/companion/secret_review/gptoss-20b-sft-minimal-2400.yaml --report_to=none
