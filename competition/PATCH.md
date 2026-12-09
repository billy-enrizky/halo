# Patch: Gemma 4 full-Liger config

## Files

- `examples/sft/gemma4/gemma4-fineweb-lora.yaml`: `use_liger_kernel: true` and `fused_linear_cross_entropy: true`, EP2.
- `examples/sft/gemma4/gemma4-fineweb-lora-baseline.yaml`: the same recipe with `use_liger_kernel: false`.
- `examples/sft/gemma4/gemma4-fineweb-lora-ep8.yaml`: the EP8 probe used for the 16,384 OOM check.

## Before and after

Before, the base leaves the whole Liger stack off: RMSNorm, rotary, SwiGLU and the fused loss are all native, and the 262,144-wide plane is built and discarded every step. After, the candidate enables the Liger stack and the fused softcapped loss. The 1.3580x is the full-stack gain, not the fused head alone.

## Apply and test

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 2 --attn sdpa \
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \
  --data competition/data/gemma-fineweb-1048576 \
  --data-rel competition/data/gemma-fineweb-1048576
```

## Expected result

The seven points give 1.3580x, and peak allocation at 8,192 tokens falls from 128.50 to 98.92 GiB. Both sides OOM at 16,384 and 32,768 tokens at EP2, and the EP8 16,384 probe also OOMs.

## Limit

This is a config-level result, not a new kernel: the base disables the whole Liger stack, so the gain is the stack. Parity is measured on the same recipe at 1,024 tokens: the native and fused head paths give an identical loss (absolute delta 0.0) and a LoRA-gradient cosine of 0.9989461868024915 over 230 trainable tensors (`competition/results/gemma-parity-1024.json`).
