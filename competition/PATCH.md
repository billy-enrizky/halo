# Patch: a shape policy around Qwen3-4B's Liger stack

## Files

- `halo/entrypoints/model_setup.py`: `liger_off_for_shape` and `FA3_LIGER_OFF_MAX_LENGTH`, the shape policy.
- `halo/model_loading/liger/cross_entropy.py`: the same cutoff inside `build_lce_forward`, so a forward that
  bypasses `model_setup` still takes the native head at a short sequence.
- `tests/cpu/config/test_liger_shape_policy.py`: the policy cases.
- `examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml` and its `-baseline` sibling: the recipe both sides run.

The harness copies that recipe into both trees, so the config is identical on the base and head sides and the
policy code is the only difference between them. Liger stays at its base-commit default (on) on both sides.

## Before and after

The base commit already applies Liger's fused linear cross-entropy for qwen3 whenever the config asks for it:
its log reads `Applying Liger Kernel for qwen3: {... 'fused_linear_cross_entropy': True ...}`. So the fused
capability is not what this branch adds.

What it adds is a shape decision. The stack's fixed kernel cost is a constant per step, so at a batch-1 short
sequence it exceeds the logits plane it removes. Above a cutoff the fused path wins again. The policy turns
the stack off at 1,024 tokens under any backend and at 2,048 under FlashAttention-3, where the attention no
longer hides the non-attention share.

Measured with both sides running the recipe as written, 30 steps per launch and throughput counted over steps
6 to the end, three launches per side:

| point | base s | head s | ratio |
| --- | --- | --- | --- |
| 1,024x1 | 0.18125 | 0.16028 | 1.1308 |
| 2,048x1 | 0.16458 | 0.15542 | 1.0589 |
| 4,096x1 | 0.18653 | 0.17292 | 1.0787 |
| 8,192x1 | 0.32458 | 0.33028 | 0.9827 |
| 16,384x1 | 0.63917 | 0.64569 | 0.9899 |
| 32,768x1 | 1.26958 | 1.28472 | 0.9882 |

Geometric mean over eleven points 1.0175x, five of eleven above 1.0. Two caveats are recorded rather than
smoothed: the wins land where the policy is active, and the 4,096 point sits where the policy is inactive and
both sides should match, so that point needs the kit's interleaved design to confirm.

## Why it is safe

The policy changes which kernel computes the loss, not the objective. Parity under FlashAttention-3 at 4,096
and 8,192 tokens: loss deltas 0.0000005 and 0.0000002, LoRA-gradient cosines 0.9999895295591547 and
0.9999938731566251 over 288 trainable tensors. Records: `competition/results/qwen-fa3-parity.json`.
