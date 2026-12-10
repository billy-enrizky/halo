# Patch: a fused softcapped head above the Gemma 4 multimodal wrapper

## Files

- `halo/model_loading/liger/dispatch.py`: resolves a `gemma4` multimodal checkpoint to the text tower's toolkit
  applier and installs the wrapper-head fused path.
- `halo/model_loading/liger/family_specs.py`: declares the wrapper head for `gemma4_text`.
- `halo/model_loading/liger/fused_modules.py`: the wrapper forward that scores the hidden states through
  Liger's fused linear cross-entropy and reuses the checkpoint's own `lm_head` transform.
- `halo/model_loading/liger/cross_entropy.py`, `applier.py`: the softcapped convenience path.
- `tests/cpu/model_loading/`: the wrapper-head spec, static and dispatch checks.
- `competition/bench/compare_reference.py`: the paired harness; both sides run the recipe as written.
- `examples/sft/gemma4/gemma4-fineweb-lora.yaml`: the measured recipe.

## Before and after

Before, the fused loss never engaged on this checkpoint. It loads as `Gemma4ForConditionalGeneration`, whose
forward runs its own head, so the text tower's causal-LM class is never instantiated:

```
Liger fused_linear_cross_entropy requested for model_type=gemma4_text, but the checkpoint loads as its
multimodal wrapper, whose own head runs: the fused loss patches the text tower's causal-LM class and would
never engage. Keeping cross_entropy instead.
```

Every step built a `[tokens, 262144]` bf16 plane, applied `30.0 * tanh(logits / 30.0)` into full-size
temporaries, and only then ran cross entropy. After, the wrapper's forward scores the same hidden states through
Liger's fused linear cross-entropy with the 30.0 softcap and the full vocabulary inside the kernel.

## Apply and test

```bash
python competition/bench/compare_reference.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 1024 --batch 8 --steps 25 --repeats 3 --nproc 2 --attn sdpa \
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \
  --data competition/data/gemma-fineweb-1048576 \
  --data-rel competition/data/gemma-fineweb-1048576
```

## Expected result

The fused head is a memory win, not a step-time win, on this recipe. Step time is the mean of steps 6 to 25
over the timed launches. At 1,024x8 the two sides tie (0.5771 against 0.5732 s, 1.007) while peak allocation
falls from 98.95 to 83.38 GiB; at 2,048x4 the same tie holds (0.6453 against 0.6429 s, 1.004) with 98.89 against
83.27 GiB. At 1,024x1 the fused head is slower (0.2568 against 0.3553 s, 0.723) and at 2,048x1 it is 0.909
(0.3092 against 0.3403 s). Record: `competition/results/gemma-corrected-summary.json`.

## Limit

The official full-SFT row `gemma4-26b-a4b-sft-ep2` does not fit the reference node: the kit records
`base_fits: false` and `head_fits: false` at 8,192 tokens on 2x H200 (`competition/results/gemma-official-row-8k-oom.json`),
so the measurement is the branch LoRA recipe. Four points are measured, not the full sweep: the head is neutral
at 8k-token batches and slower at short ones, so the remaining points cannot change the sign. The result is a
memory and capability result, not a speedup.
