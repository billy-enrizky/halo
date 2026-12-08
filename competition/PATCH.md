# Patch: a fused head for Inkling-2-Mini

## Files

- `halo/model_loading/liger/cross_entropy.py`: sends a head with a softcap or vocabulary cut through `fused_head_ce_sum`, which applies both inside Liger's fused linear cross-entropy.
- `halo/model_loading/liger/family_specs.py`: declares `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`, `Inkling2LoopForCausalLM` and `Inkling2LoopForConditionalGeneration`.
- `halo/models/head_transform.py`: lets `HeadTransform.project` upcast before the logit scale and softcap, matching the family's head order.
- `tests/cpu/liger/test_liger_inkling2_fused_head.py`: loss and gradient parity, vocabulary cut, normalization, and the applier's offered flags.
- `examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml`: the recipe used for the measurement.

## Before and after

Before, the family spec declared no causal-LM head, so Halo logged `fused_linear_cross_entropy` as unsupported and trained with the native head. The fused loss never ran. After, the head is recognized, the softcap and vocabulary cut are applied inside the kernel, and the native and fused losses agree at 4,096 tokens to the last recorded digit: both 2.099186420440674. LoRA gradient cosine is 0.9999546 and the maximum absolute gradient delta is 3.33e-05.

## Apply and test

```bash
python -m pytest tests/cpu/liger/test_liger_inkling2_fused_head.py -q
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml \
  --data competition/data/inkling-fineweb-1048576 \
  --data-rel competition/data/inkling-fineweb-1048576
```

## Expected result

The nine defined points give 1.0335x, the twelve defined points 1.0363x, and peak allocation at 16,384 tokens falls from 131.30 to 95.62 GiB. The 16,384-token batch-1 point is 1.0120x on the steady launches (the raw all-launch mean is 0.9658x because the first head launch is a warmup); it is a 1.2% speedup. Both sides are OOM at 32,768 tokens batch 1 and at 16,384 tokens batch 2, and at 2k batch 16, 4k batch 8 and 8k batch 4.

## Limit

One H200 is measured. The gain is modest because the model's expert and looped-layer compute dominates the step; the head is a smaller fraction than in a dense 30B model.
