# Muse Glimmer 30B SFT on Halo with a fused softcapped head

Team lead: @billy-enrizky

## What this is

Muse Glimmer is Meta's 30B dense vision-language model. It has a 202,048-token vocabulary and applies an output multiplier followed by a tanh softcap before cross entropy. Halo 1.3.0 can load it through `AutoModelForImageTextToText`, but the participant package has no Muse recipe and the base head materializes the full logits plane.

This entry adds the smallest Halo path that makes Muse Glimmer trainable and fast on text-only SFT. It also measures the change on exact-length FineWeb-Edu rows.

## Method

The model is `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.

The recipe uses:

- 8x H200, one node, FSDP2
- LoRA r16, alpha 32, on the text attention projections only
- FA3 on H200
- BF16 weights and activations
- gradient checkpointing
- batch size 1
- four optimizer steps per launch
- seed 42

The optimization is Liger 0.8.4's Muse Glimmer fused linear cross-entropy. It folds `output_multiplier` into the hidden states and passes `final_logit_softcapping` to the kernel. The fused path never materializes the `[tokens, 202048]` logits plane or its softcap temporaries.

Halo needed one compatibility fix. Liger's Muse Glimmer forward reads the deprecated `outputs.image_hidden_states` property. Transformers 5.24.1 implements that property as `image_outputs.pooler_output`, and a text-only batch has `image_outputs=None`. The first real run failed at that line. `halo/models/families/muse_glimmer.py` now returns `None` when there are no image outputs, and the loader applies it for `model_type=muse_glimmer`. The regression test is `tests/cpu/models/test_muse_glimmer_support.py`.

## Results

The first H200 sweep uses exact 1,024, 2,048, 4,096, 8,192, 16,384, and 32,768-token rows cut from one 1,048,576-token FineWeb-Edu slice. The token slice is 4.0 MB and is committed with the entry.

| Sequence | Base step | Fused step | Speedup | Base peak | Fused peak |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 0.6833 s | 0.6700 s | 1.0199x | 67.37 GiB | 66.82 GiB |
| 2,048 | 1.0067 s | 0.8367 s | 1.2032x | 70.38 GiB | 67.46 GiB |
| 4,096 | 1.7133 s | 1.4033 s | 1.2209x | 76.41 GiB | 68.76 GiB |
| 8,192 | 3.1800 s | 2.5933 s | 1.2262x | 89.63 GiB | 71.35 GiB |
| 16,384 | 6.3233 s | 5.3900 s | 1.1732x | 116.70 GiB | 77.17 GiB |
| 32,768 | OOM | 9.80 s | fit versus OOM | OOM | 91.37 GiB |

The geometric mean of the five defined speedups is 1.1660x. Each point has three repeats per side.

At 32,768 tokens, the eager head failed in `torch.nn.functional.cross_entropy` while allocating 24.66 GiB. The fused run completed four steps.

### Largest batch that fits

The base side holds about 16,000 to 20,000 tokens per rank before it exhausts the 141 GiB H200. A two-step
probe confirms batch 20 at 1k, 8 at 2k, 4 at 4k, 2 at 8k and 1 at 16k, with the next step up failing to
allocate at 2k, 4k, 8k and 16k. At 32,768 tokens it fails at batch 1.

The 8,192-token batch-2 point is measured end to end:

| Side | Step (s) | Peak allocated (GiB) |
| --- | --- | --- |
| Base | 6.13 | 116.70 |
| Fused | 4.98 | 77.17 |

That is a 1.2309x speedup and 39.53 GiB less peak allocation at double the batch size. The remaining
max-batch points are listed as open in the manifest rather than estimated.

### H100 confirmation

The same harness on 8x H100 at 1,024 tokens: base 0.83 s per step, fused 0.80 s, a 1.0375x speedup.

### Parity

One model, one 1,024-token batch, and one set of LoRA adapters were run through the native and fused losses in one process.

| Metric | Native | Fused |
| --- | --- | --- |
| Loss | 2.3735456466674805 | 2.374194383621216 |
| Peak allocated | 73.59 GiB | 71.03 GiB |

The absolute loss delta is 0.0006487. The LoRA gradient cosine is 0.999869. The maximum absolute gradient delta is 0.000445.

## Reproduce

Inside the Halo 1.3.0 Hopper image, from the repository root:

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

The harness materializes the base commit and the current commit from Git, copies the same config and token slice into both, and runs paired eight-GPU launches. It downloads no private data and installs nothing.

## Third-party materials

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- `HuggingFaceFW/fineweb-edu`, sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Liger Kernel 0.8.4, Muse Glimmer applier
- transformers 5.24.1, Muse Glimmer implementation
- Halo 1.3.0, competition branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Platforms used

- Modal: all GPU runs, including the 8x H200 sweep, the 8x H100 confirmation, the 1x H200 parity run and the batch-size probes. The Modal app is `competition/modal/halo_muse.py`.
- Hugging Face Hub: the public Muse Glimmer checkpoint and the public FineWeb-Edu sample.
- Halo: the training framework and the patched Muse Glimmer path.

## Limits

Every batch-size-1 point has three repeats per side on 8x H200. The max-batch sweep is complete at 8,192
tokens only; the rest are probed for fit but not measured at three repeats. The B200 and B300 comparison is
not measured, so the entry claims one GPU type. The recipe covers text-only rows and does not train the
vision tower. The 32,768-token base point is an OOM, not a timing.

The one thing this entry does not have is a measured default to beat. Halo ships no Muse recipe and the
participant package has no `opt-meta` row, so the baseline here is the same recipe with Liger's fused loss
switched off. The comparison is therefore the head and nothing else, which is what makes the 1.17x to
1.23x attributable.
