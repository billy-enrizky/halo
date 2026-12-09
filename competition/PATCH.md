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
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --points 1024x1,2048x1,4096x1,8192x1 --repeats 3 \
  --root /mnt/halo/inkling-official --out /mnt/halo/inkling-official/run
```

The custom four-step FineWeb harness remains available as the negative:
`competition/bench/compare_muse.py` with `examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml`.

## Expected result

On the official `inkling2-mini-sft-lora-1gpu` row, one H200, 25 steps, three repeats and UltraChat, the
four batch-1 points are 1.0086x, 1.0062x, 1.0002x and 1.0011x. The geometric mean is 1.0040x and `compare.py`
reports gain 1.0 with zero points outside noise. The official row is flat.

The earlier custom four-step FineWeb harness reported 1.0335x over nine points, but the official 25-step
UltraChat row reports 1.0011x at the same 8k batch-1 shape. The custom 1.0335x is not reproducible and is
recorded as a negative, not the track result.

The patch's real effect on the custom recipe is memory: peak allocation at 16,384 tokens falls from 131.30 to
95.62 GiB, a 35.68 GiB reduction. Both sides run out of memory at 32,768 tokens batch 1, and the official
largest-batch, 16k and 32k points are not measured.

## Limit

One H200 is measured. The official result is flat, within noise. The model's expert and looped-layer compute
dominates the step, and the fused head does not move the official 25-step row. The opt-inkling track has no
credible first-place thesis on the official protocol and is recorded as a blocked/negative entry.
