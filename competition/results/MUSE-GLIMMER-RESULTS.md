# Muse Glimmer 30B Halo optimization results

Every number here comes from a run on Modal on the Halo 1.3.0 Hopper image. The raw records are the
`compare-*.json` and `parity-*.json` files in this directory.

## Model and job

- Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Parameters: 29,814,965,248 on the text-only LoRA run
- Trainable LoRA parameters: 38,338,560 (0.13 percent)
- LoRA target: text attention `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`
- Hardware: 8x H200, one node, FSDP2 over 8 ranks
- Attention: FA3 for the sweep, SDPA in the recipe default
- Gradient checkpointing: enabled, non-reentrant
- Precision: BF16 weights and activations
- Data: 1,048,576 FineWeb-Edu tokens, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Tokenizer: the Muse Glimmer tokenizer at the model revision
- Shape: exact token windows, four optimizer steps, seed 42

The token slice is `competition/data/muse-fineweb-1048576/`: one 4.0 MB `.ds` file, its `.ds.index`,
and a metadata line naming the Muse tokenizer. The SHA-256 of the token file is
`95ea7e1e6e428485c601334ee6cef9a2be8f4a4761551aa2866a13478c0f9122`.

## Batch size 1, three repeats per side

| Sequence | Base step (s) | Fused step (s) | Speedup | Base peak (GiB) | Fused peak (GiB) |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 0.6833 | 0.6700 | 1.0199x | 67.37 | 66.82 |
| 2,048 | 1.0067 | 0.8367 | 1.2032x | 70.38 | 67.46 |
| 4,096 | 1.7133 | 1.4033 | 1.2209x | 76.41 | 68.76 |
| 8,192 | 3.1800 | 2.5933 | 1.2262x | 89.63 | 71.35 |
| 16,384 | 6.3233 | 5.3900 | 1.1732x | 116.70 | 77.17 |
| 32,768 | OOM | 9.80 | fit versus OOM | OOM | 91.37 |

The geometric mean of the five defined speedups is **1.1660x**. The 32,768 point is a fit-versus-OOM
result, not a speed ratio: all three base launches failed in `torch.nn.functional.cross_entropy` while
allocating 24.66 GiB, and the fused runs completed at 9.81, 9.78 and 9.81 s.

Per-repeat records: `compare-s1024-b1.json`, `compare-s2048-b1.json`, `compare-s4096-b1.json`,
`compare-s8192-b1.json`, `compare-s16384-b1.json`, `compare-s32768-b1.json`.

## Largest batch that fits

A probe ran the base side with two steps at each candidate batch size. Only the allocation result is
read from it, so the probe records are not kept.

| Sequence | Base batch 1 peak (GiB) | Probed | Verdict |
| --- | --- | --- | --- |
| 1,024 | 67.37 | 16, 20 | both fit |
| 2,048 | 70.38 | 8, 12 | 8 fits, 12 OOM |
| 4,096 | 76.41 | 4, 6 | 4 fits, 6 OOM |
| 8,192 | 89.63 | 2, 3 | 2 fits, 3 OOM |
| 16,384 | 116.70 | 2 | 2 OOM |

The base fits about 16,000 to 20,000 tokens per rank before it runs out of the 141 GiB H200. The
max-batch points beyond 8,192 at batch 2 were not measured: the Modal workspace reached its spend
limit. The manifest marks them as open rather than guessing.

### 8,192 tokens at batch size 2

| Side | Step (s) | Peak allocated (GiB) |
| --- | --- | --- |
| Base | 6.13 | 116.70 |
| Fused | 4.98 | 77.17 |

One repeat per side: a 1.2309x speedup and 39.53 GiB less peak allocation. Record:
`compare-s8192-b2.json`.

## Parity

One model, one 1,024-token batch, and one set of LoRA adapters went through the native softcapped head
and Liger's fused loss in one process.

| Metric | Value |
| --- | --- |
| Native loss | 2.3735456466674805 |
| Fused loss | 2.374194383621216 |
| Absolute loss delta | 0.0006487369537353516 |
| Native peak | 73.59 GiB |
| Fused peak | 71.03 GiB |
| LoRA gradient cosine | 0.999869092489628 |
| Maximum absolute gradient delta | 0.00044468604028224945 |
| Native gradient norm | 1.1039039245038005 |
| Fused gradient norm | 1.1054146204897486 |

Record: `parity-1024.json`.

## H100 confirmation

The same harness on 8x H100 at 1,024 tokens, batch size 1: base 0.83 s per step, fused 0.80 s, a
1.0375x speedup. It ran through the same Git-tree harness, so the H100 path is validated even though
the longer H100 sweep was not completed.

## Integration failure fixed in Halo

The first text-only run reached the first fused forward and failed because Liger's Muse Glimmer
`lce_forward` reads `outputs.image_hidden_states`. Transformers 5.24.1 implements that deprecated
property as `self.image_outputs.pooler_output`, and a text-only batch has `image_outputs=None`.

`halo/models/families/muse_glimmer.py` returns `None` from the property when there are no image
outputs, and `halo/model_loading/model_preparation.py` applies the patch for `model_type=muse_glimmer`.
The regression test is `tests/cpu/models/test_muse_glimmer_support.py`. The Liger head-transform and
family-coverage suites pass with the patch: 91 passed, 7 skipped, 141 subtests passed.

## What is new

- Halo runs Muse Glimmer text-only SFT through its generic multimodal class, its processor, SDPA or
  FA3, PEFT, and FSDP2. The compatibility matrix in `agent-docs/models/README.md` did not list Muse.
- `fused_linear_cross_entropy: true` uses Liger 0.8.4's Muse Glimmer applier, which folds
  `output_multiplier` into the hidden states and applies `final_logit_softcapping` inside the kernel.
- The text-only output patch is the Halo-side fix that makes the fused path work at all.
- The 4 MB exact-length FineWeb token slice is a deterministic benchmark artifact for any 8-GPU Halo
  run of this model.

## Reproduce

From the repository root inside the Halo 1.3.0 Hopper image on one 8-GPU node:

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

`compare_muse.py` materializes the base commit and the current commit from Git, copies the same config
and token slice into both, and runs paired launches with the same seed and data. It downloads only
public models and data and installs nothing.
