# Patch: GPT-OSS full-Liger config

## Files

- `examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8.yaml`: `use_liger_kernel: true`, `fused_linear_cross_entropy: true`, `moe_balancing: aux_loss`, `output_router_logits: true`, EP8.
- `examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8-baseline.yaml`: the same recipe with `use_liger_kernel: false`.

## Before and after

Before, the base leaves the whole Liger stack off and the 201,088-wide plane is built and discarded every step. After, the candidate enables the Liger stack and Halo's built-in GPT-OSS fused loss, which adds the router auxiliary loss after the fused cross-entropy. This entry does not add a new kernel; it measures the built-in path.

## Apply and test

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --steps 4 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8.yaml \
  --data competition/data/gptoss-fineweb-1048576 \
  --data-rel competition/data/gptoss-fineweb-1048576
```

## Expected result

The eleven points give 1.1156x, and peak allocation at 32,768 tokens falls from 105.80 to 40.89 GiB. Parity at 1,024 tokens: native loss 8.19166374206543, fused loss 8.191665649414062, gradient cosine 0.9997943551.

## Limit

This is a config-level measurement of a built-in path, not a new kernel. The base disables the whole Liger stack.
