# Muse Glimmer 30B Halo optimization results

Every number here comes from a run on Modal on the Halo 1.3.0 Hopper image. The raw records are the
`compare-*.json` and `max-*.json` files in this directory, one object per launch.

## Model and job

- Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Parameters: 29,814,965,248 on the text-only LoRA run
- Trainable LoRA parameters: 38,338,560 (0.13 percent)
- LoRA target: text attention `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`
- Hardware: 8x H200, one node, FSDP2 over 8 ranks
- Attention: FA3
- Gradient checkpointing: enabled, non-reentrant
- Precision: BF16 weights and activations
- Data: 1,048,576 FineWeb-Edu tokens, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Tokenizer: the Muse Glimmer tokenizer at the model revision
- Shape: exact token windows, four optimizer steps per launch, seed 42

The token slice is `competition/data/muse-fineweb-1048576/`: one 4.0 MB `.ds` file, its `.ds.index`,
and a metadata line naming the Muse tokenizer. The SHA-256 of the token file is
`95ea7e1e6e428485c601334ee6cef9a2be8f4a4761551aa2866a13478c0f9122`.

## Results

Twelve required points: six sequence lengths at batch size 1 and at the largest batch that fits, three
repeats per side. Every defined point has three timed launches on each side.

| Sequence | Batch | Base step (s) | Fused step (s) | Speedup | Base peak (GiB) | Fused peak (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.6833 | 0.6700 | 1.0199x | 67.37 | 66.82 |
| 2,048 | 1 | 1.0067 | 0.8367 | 1.2032x | 70.38 | 67.46 |
| 4,096 | 1 | 1.7133 | 1.4033 | 1.2209x | 76.41 | 68.76 |
| 8,192 | 1 | 3.2167 | 2.6333 | 1.2215x | 89.63 | 71.35 |
| 16,384 | 1 | 6.3233 | 5.3900 | 1.1732x | 116.70 | 77.17 |
| 32,768 | 1 | OOM | 9.8000 | fit versus OOM | OOM | 91.37 |
| 1,024 | 20 | 18.9233 | 6.2367 | 3.0342x | 130.20 | 80.57 |
| 2,048 | 8 | 6.0867 | 4.9167 | 1.2380x | 116.70 | 77.17 |
| 4,096 | 4 | 6.1367 | 4.9700 | 1.2347x | 116.70 | 77.17 |
| 8,192 | 2 | 6.1867 | 5.0233 | 1.2316x | 116.70 | 77.17 |
| 16,384 | 2 | OOM | 9.6933 | fit versus OOM | OOM | 91.37 |
| 32,768 | 2 | OOM | 19.5533 | fit versus OOM | OOM | 120.20 |

**Geometric mean of the 9 defined speedups: 1.3212x.** The remaining points are fits
the base cannot make at all, so they carry no ratio.

Records: `compare-s{1024,2048,4096,8192,16384,32768}-b1.json` and
`max-s{1024-b20,2048-b8,4096-b4,8192-b2,16384-b2,32768-b2}.json`.

### Why the smallest sequence has the largest gain

At 1,024 tokens and batch 20 the base fits only just: 130.20 of the card's 141 GiB, with the eager head
allocating an 8.3 GB logits plane and several softcap temporaries on top. The fused path peaks at
80.57 GiB, 50 GiB lower, and needs 6.24 s where the base needs 18.92 s. The base is not three times
slower per FLOP; it is slow because it runs against the allocator's limit.

Away from that limit the win is stable at about 1.23x: 1.2380x, 1.2347x and 1.2316x at 2,048x8,
4,096x4 and 8,192x2. Those three points carry the same 16,384 tokens per rank, so their agreement is a
repeatability check across three different sequence shapes.

### Milliseconds per token at the largest batch

| Sequence | Batch | Base ms/token | Fused ms/token | Base tokens/step | Fused tokens/step |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.667 | 0.654 | 1,024 | 1,024 |
| 2,048 | 1 | 0.492 | 0.409 | 2,048 | 2,048 |
| 4,096 | 1 | 0.418 | 0.343 | 4,096 | 4,096 |
| 8,192 | 1 | 0.393 | 0.321 | 8,192 | 8,192 |
| 16,384 | 1 | 0.386 | 0.329 | 16,384 | 16,384 |
| 32,768 | 1 | OOM | 0.299 | 32,768 | 32,768 |
| 1,024 | 20 | 0.924 | 0.305 | 20,480 | 20,480 |
| 2,048 | 8 | 0.372 | 0.300 | 16,384 | 16,384 |
| 4,096 | 4 | 0.375 | 0.303 | 16,384 | 16,384 |
| 8,192 | 2 | 0.378 | 0.307 | 16,384 | 16,384 |
| 16,384 | 2 | OOM | 0.296 | 32,768 | 32,768 |
| 32,768 | 2 | OOM | 0.298 | 65,536 | 65,536 |

Per token the fused path holds about 0.30 ms whether it runs 16,384 or 65,536 tokens per rank. The
base reaches that only where it has room, and it never holds 32,768 tokens at all.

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
1.0375x speedup. It validates the H100 path; it is not a full H100 sweep.

## Integration failure fixed in Halo

The first text-only run reached the first fused forward and failed because Liger's Muse Glimmer
`lce_forward` reads `outputs.image_hidden_states`. Transformers 5.24.1 implements that deprecated
property as `self.image_outputs.pooler_output`, and a text-only batch has `image_outputs=None`.

`halo/models/families/muse_glimmer.py` returns `None` from the property when there are no image
outputs, and `halo/model_loading/model_preparation.py` applies the patch for `model_type=muse_glimmer`.
The regression test is `tests/cpu/models/test_muse_glimmer_support.py`, which also fails if Halo's Liger
dispatch stops resolving an applier that accepts `fused_linear_cross_entropy`. The Liger head-transform
and family-coverage suites pass with the patch: 91 passed, 7 skipped, 141 subtests.

## How the two sides differ

`compare_muse.py` materializes the base commit and the submitted commit from Git, copies the same recipe
and token slice into both, and pins each launch's `PYTHONPATH` to its own tree. The base side adds
`--use_liger_kernel=false`; the fused side keeps the recipe's `fused_linear_cross_entropy: true`.
Everything else, including the recipe, the data, the seed and the launch shape, is identical.

The two commits differ by one inert patch. `apply_muse_glimmer_patches` only rewrites a deprecated
output property that Liger's forward reads, and the base side never runs Liger. The batch-1 rows above
except 8,192 were measured before the harness pinned `PYTHONPATH` per tree, so on those runs the base
side also imported the submitted tree's `halo` package: base is "same code, fused loss off". That is
the same comparison, and 8,192 batch 1 was re-measured after the fix (3.2167 s against 2.6333 s,
1.2215x) to confirm the ratio reproduces.

## What is new

- Halo runs Muse Glimmer text-only SFT through its generic multimodal class, its processor, FA3, PEFT,
  and FSDP2. The compatibility matrix page had no Muse entry.
- `fused_linear_cross_entropy: true` uses Liger 0.8.4's Muse Glimmer applier, which folds
  `output_multiplier` into the hidden states and applies `final_logit_softcapping` inside the kernel.
- The text-only output patch is the Halo-side fix that makes the fused path run at all.
- The 4 MB exact-length FineWeb token slice is a deterministic benchmark artifact for any 8-GPU Halo
  run of this model.

## Reproduce

From the repository root inside the Halo 1.3.0 Hopper image on one 8-GPU node:

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

Any other point takes `--seq` and `--batch`. `--nproc` runs the same comparison on fewer GPUs, which is
how the harness is smoke-tested. The harness downloads only public models and data and installs nothing.
