# Patch: a fused head above the Mistral 3 wrapper

## Files

- `halo/models/families/mistral3.py`: replaces the wrapper forward with one that scores the same hidden states through `LigerForCausalLMLoss`.
- `halo/model_loading/model_preparation.py`: calls the patch from `apply_family_patches` when a `mistral3` config's text tower is `mistral4`.
- `examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml`: the recipe used for the measurement.
- `competition/bench/compare_mistral.py`: the paired harness; its default discards the first compile launch on each side, matching the reference kit.

## Before and after

Before, `mistral4` did not opt into `fused_linear_cross_entropy`, and the checkpoint loads as `Mistral3ForConditionalGeneration`, so patching `Mistral4ForCausalLM` would not reach the wrapper. The 131,072-token head built and discarded its logits plane on every step. After, the wrapper forward calls the fused loss on the same hidden states, the tower's own Liger kernels stay on, and the loss moves less than 0.3 percent.

## Apply and test

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn sdpa \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

## Expected result

The nine defined ratios give 1.0451x and the five batch-1 ratios give 1.0493x. At 8,192 tokens the harness prints 5.3438 s base and 5.1862 s fused after discarding the first compile launch; the raw base launches are 11.3875, 5.3375 and 5.35 s and the raw head launches are 5.1375, 5.175 and 5.1975 s. The 16,384 x2 and 32,768 batch-1 base sides OOM while the fused side fits; the 32,768 x2 probe OOMs on both sides.

## Limit

Two measured launches remain per side, and the noise margins are wide. The 1.0451x is nominal. Loss parity is measured on the public checkpoint. Gradient parity is measured on the same `mistral3` wrapper at 24B: identical loss and a LoRA gradient cosine of 0.999956.
