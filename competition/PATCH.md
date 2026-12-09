# Patch: Qwen3-4B full-Liger config

## Files

- `examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml`: `use_liger_kernel: true` and `fused_linear_cross_entropy: true`.
- `examples/sft/qwen3/qwen3-4b-fineweb-lora-baseline.yaml`: the same recipe with `use_liger_kernel: false`.

## Before and after

Before, the base leaves the whole Liger stack off: the 151,936-wide plane is built and discarded every step. After, the candidate enables the Liger stack and the fused loss. The 1.0977x is the full-stack gain, not the fused head alone.

## Apply and test

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

## Expected result

The nine points give 1.0977x, and peak allocation at 16,384 tokens falls from 129.10 to 80.00 GiB. At 1,024 tokens batch 1 the run keeps the base path and measures 1.0000x against the base; the fused control measured 0.9132x and the native-head fallback 0.9429x. Both sides OOM at 32,768 tokens batch 1.

## Limit

This is a config-level result, not a new kernel: the base disables the whole Liger stack, so the gain is the stack. Parity is measured on the same recipe at 1,024 tokens: the native and fused paths give an identical loss (absolute delta 0.0) and a LoRA-gradient cosine of 0.9999796489924732 over 288 trainable tensors (`competition/results/qwen-parity-1024.json`).
