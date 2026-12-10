# Patch: Qwen3-4B fused head under FlashAttention-3

## Files

- `examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml`: `use_liger_kernel: true`, `fused_linear_cross_entropy: true` and `attn_implementation: flash_attention_3`.
- `examples/sft/qwen3/qwen3-4b-fineweb-lora-baseline.yaml`: the same recipe with `use_liger_kernel: false`.
- `halo/entrypoints/model_setup.py`: `liger_off_for_shape` and `FA3_LIGER_OFF_MAX_LENGTH`, the shape-aware policy.
- `tests/cpu/config/test_liger_shape_policy.py`: the policy cases.

## Before and after

Before, the recipe pinned SDPA, which is not Halo's Hopper default, and the base left the whole Liger stack off, so the 151,936-wide plane was built and discarded every step. After, the recipe runs FlashAttention-3 on both sides and the candidate enables the Liger stack and the fused loss. The shape-aware policy keeps the stack off at the batch-1 shapes where its fixed kernel cost exceeds the plane it removes: 1,024 tokens under any backend and 2,048 under FlashAttention-3. The 1.3816x is the same-recipe A/B of the fused head; the FlashAttention-3 recipe adds a further end-to-end gain against the earlier SDPA measurement at 4,096 tokens, 0.5200 s to 0.1867 s, 2.7857x.

## Apply and test

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn flash_attention_3 \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

## Expected result

The nine points give 1.3816x, and peak allocation at 16,384 tokens falls from 104.3 to 55.0 GiB. At 32,768 tokens batch 1 the base runs out of memory and the fused path fits at 102.4 GiB, 1.8900 s per step.

## Limit

This is a config-level result plus a small policy, not a new kernel. Parity under FlashAttention-3 is measured at 4,096 and 8,192 tokens: loss deltas of 0.0000005 and 0.0000002, LoRA-gradient cosines of 0.9999895295591547 and 0.9999938731566251, and maximum absolute gradient deltas of 0.0000425 and 0.0000554 over 288 trainable tensors (`competition/results/qwen-fa3-parity.json`). The 1,024- and 2,048-token batch-1 points are policy parity, not kernel gains.
