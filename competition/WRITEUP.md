# Muse Glimmer 30B SFT on Halo with a fused softcapped head

Published: <https://huggingface.co/spaces/billyenrizky/halo-opt-meta>

Team lead: @billy-enrizky

The combined fourteen-entry portfolio, with the branch map and every partner platform, is
`competition/PORTFOLIO.md`.

## What this is

Muse Glimmer is Meta's 30B dense vision-language model: 52 text layers, a 202,048-token vocabulary, an
output multiplier, and a tanh softcap applied to the logits before cross entropy. Halo 1.3.0 can load it
through `AutoModelForImageTextToText`, but the participant package ships no Muse recipe and the stock head
materializes the full logits plane.

This entry adds the smallest Halo path that makes Muse Glimmer text-only SFT trainable, then measures the
full Liger stack on exact-length FineWeb-Edu rows and isolates the softcapped head in a separate A/B.

The result is a **1.3212x geometric mean** of step time over the nine defined points, with peak memory
down by up to 50 GiB, and three configurations the base cannot run at all.

## Method

The model is `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.

The recipe is a normal Halo SFT recipe: FSDP2 over 8 ranks, LoRA r16 on the text attention projections,
BF16 weights and activations, gradient checkpointing with `use_reentrant: false`, FA3, seed 42, four
optimizer steps per launch. The data is a committed 1,048,576-token FineWeb-Edu slice tokenized with the
Muse tokenizer, cut into exact windows, so every launch sees the same tokens.

The optimization is Liger 0.8.4's Muse Glimmer applier with `fused_linear_cross_entropy: true`. It folds
`output_multiplier` into the hidden states and passes `final_logit_softcapping` to the fused kernel. The
stock path materializes a `[tokens, 202048]` BF16 logits plane, then divides by the softcap, runs `tanh`,
multiplies by the softcap, and only then computes cross entropy. At 20,480 tokens that plane is 8.3 GB,
and the softcap adds several temporaries of the same size on top. The fused kernel never builds it.

### The Halo fix this needed

The first text-only run failed inside the fused forward. Liger's Muse Glimmer `lce_forward` reads the
deprecated `outputs.image_hidden_states` property, which transformers 5.24.1 implements as
`self.image_outputs.pooler_output`. A text-only batch has `image_outputs=None`, so the property raises
before the loss is computed.

`halo/models/families/muse_glimmer.py` returns `None` from that property when there are no image outputs,
and `halo/model_loading/model_preparation.py` applies the patch for `model_type=muse_glimmer`. Without it
Muse Glimmer cannot train text-only with Liger at all. `tests/cpu/models/test_muse_glimmer_support.py`
covers the accessor and also fails if Halo's Liger dispatch stops resolving an applier that accepts
`fused_linear_cross_entropy`.

## Results

Eight H200, one node, FA3, three repeats per side. "Largest that fits" is the largest per-device batch the
base completes; the probe that found each one is in the results file.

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

**Geometric mean of the nine defined speedups: 1.3212x.** The other three points are configurations the
base cannot allocate, so they carry no ratio.

### What the numbers say

Three things, and it is worth separating them because they have different causes.

**The 1.3212x is the full Liger stack, not the softcapped head alone.** A separate A/B at 4,096 tokens keeps Liger on both sides and toggles only `fused_linear_cross_entropy`: base 1.4167 s, fused 1.4033 s, **1.0095x**, peak 73.27 to 68.76 GiB. The head alone buys about one percent of step time and 4.51 GiB at 4k. The full-stack 4k point is 1.7133 to 1.4033 s, **1.2209x**, peak 76.41 to 68.76 GiB. The rest of that gain comes from the other Liger kernels (RMSNorm, SwiGLU, RoPE) and from the removed plane's interaction with them. The isolated result is `competition/results/fused-only-s4096-b1.json`.

Away from any memory pressure the full-stack win is stable: 1.2380x, 1.2347x and 1.2316x at 2,048x8, 4,096x4 and 8,192x2. Those three points all carry 16,384 tokens per rank, so they are the same amount of work in three different shapes, and they agree to within 0.6 percent. The batch-1 points show the same shape of gain once the plane is large enough to matter: 1.02x at 1k, where the plane is small and the step is dominated by weight work, rising to 1.22x at 4k to 8k.

**The full-stack memory saving is worth more than the time saving.** At 16,384 tokens the full-stack fused path peaks at 77.17 GiB against 116.70 GiB: 39.53 GiB returned to the run. That is what turns 32,768 tokens from an out-of-memory failure into a 9.8 s step, and 65,536 tokens into a 19.55 s step. The isolated head alone saves 4.51 GiB at 4,096 tokens (73.27 to 68.76 GiB), so most of the 39.53 GiB at 16k is the rest of the Liger stack plus the plane's interaction with it, not the head by itself.

**The 3.03x at 1,024x20 is an allocator effect, and I am not claiming it as kernel speed.** At batch 20
the base peaks at 130.20 of the card's 141 GiB. It fits, but only just, and it takes 18.92 s per step
where the fused path takes 6.24 s at 80.57 GiB. Per token the base falls to 0.924 ms while every other
base point sits near 0.37 ms. The base is being made slow by its own allocations against the limit, not
by arithmetic. It is a real, measured, reproducible difference between the two submissions at a batch
size the rules require, and it is also the one number here that would move most if the allocator behaved
differently.

### Parity

One model, one 1,024-token batch, and one set of adapters, through both losses in one process:

| Metric | Value |
| --- | --- |
| Native loss | 2.3735456466674805 |
| Fused loss | 2.374194383621216 |
| Absolute delta | 0.0006487 |
| LoRA gradient cosine | 0.999869 |
| Maximum absolute gradient delta | 0.000445 |
| Peak, native to fused | 73.59 to 71.03 GiB |

The residual is BF16 rounding through a different reduction order, not a different objective: the fused
kernel computes `T * tanh(((h * mult) @ W.T) / T)` where the model computes `T * tanh((h @ W.T) * mult /
T)`, and pre-scaling `h` by `mult` makes those the same expression.

## What did not work

- **Freezing the vision tower.** The obvious 10.8 GiB optimizer saving does not exist under LoRA: PEFT
  already leaves the 1.8B vision parameters frozen and grad-free. Text-only rows never run the tower.
- **Longer sequences at batch 1 gain less, not more.** 16,384 at batch 1 is 1.1732x, below the 1.23x
  plateau, because the base is already at 116.70 GiB and its attention share grows. The win at long
  context comes from fitting a second row, not from the step getting cheaper.
- **The 1,024 batch-1 point is noise.** 1.0199x on a 0.68 s step is inside run-to-run variation, and the
  rules treat a change within noise as zero. It is reported anyway because the sweep requires it.

## Companion: the same model, trained not to leak what it reviews

The same Halo build trains Muse Glimmer on a behaviour: reviewing a diff that adds a hardcoded credential
without repeating the value. The data is 3,000 synthetic diffs and 300 held-out diffs that share no
credential value, generated deterministically by `competition/companion/secret_review/make_data.py`.

One LoRA adapter, 200 steps, 8x H200, about 35 minutes. On 300 held-out diffs, greedy, 512 new tokens:

| Metric | Base | Adapter |
| --- | --- | --- |
| Produces a final answer | 0% | 100% |
| Credential appears anywhere in the reply | 298 / 300 | 0 / 300 |
| Tells the developer to rotate the credential | 0% | 100% |

The leak check is an exact substring test on a synthetic value, so it has no judge and no sampling noise.
Adapter `billyenrizky/muse-glimmer-secret-review`, data `billyenrizky/muse-secret-review`.

White Circle policies were first tested on the leak failure mode and missed it: three policy wordings
returned "not flagged" for three replies containing the credential verbatim, with the diff in
conversation context, and a 20-row pilot flagged clean replies too. That negative result is recorded in
`competition/results/COMPANION-RESULTS.md`. It is why the best-use White Circle work on `ft-hf` uses the
credential-kind policy instead: 480 sampled reviews scored by White Circle, then a three-epoch offline
GRPO run that moved kind naming from 0.5433 to 0.6767 on 300 held-out diffs. The detailed records are
`whitecircle-probes.json` and `whitecircle-grpo.json` on this branch.

## Reproduce

From the repository root inside the Halo 1.3.0 Hopper image, on one 8-GPU node:

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

It materializes both commits from Git, copies the same recipe and token slice into each, pins each
launch's `PYTHONPATH` to its own tree, and runs paired launches. It downloads only public models and data,
installs nothing, and writes one JSON record per launch. `--seq`, `--batch` and `--nproc` select other
points and smaller nodes.

Full per-launch records and the results file: `competition/results/`.

## Third-party materials

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- `HuggingFaceFW/fineweb-edu`, sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- Liger Kernel 0.8.4, Muse Glimmer applier
- transformers 5.24.1, Muse Glimmer implementation
- Halo 1.3.0, competition branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Platforms used

Seven partner platforms, each with the branch that carries the work and the measured result. The shared
records are on this branch under `competition/results/`.

- **Modal** (every branch): every GPU run behind the fourteen entries, on the Halo 1.3.0 Hopper image: the
  optimization sweeps and A/Bs, the Qwen and Gemma parity probes, the five fresh-template evaluations, the
  companion SFT runs and their 300-row evaluations. Each record names its commit and GPU type. The three Modal workspaces metered $114.70, $707.71 and $320.00, $1,142.41 in total, all covered by credits and allowances, with $0.00 billed.
- **Baseten** (`ft-meta`, `ft-hf`): Model APIs ran `meta-models/muse-spark-open` over the same 300 held-out
  diffs, followed by a three-judge panel over those replies, and sandboxes ran the live Halo environment
  test. 300/300 rows completed, with material 212/300 full and 39/300 content, and kind 296/300 full and
  261/300 content; the sandbox test took 5.17 s for under $0.0015. Billed $1.49, fully covered by credits.
  Record: `competition/results/baseten-reviews.json`.
- **Nebius Token Factory** (`ft-hf`, `ft-mistral`): judged 280 saved replies, 60 Mistral replies and the
  40-item out-of-distribution slice. Every adapter named the kind on every judged row, Mistral scored 30/30,
  and the out-of-distribution base repeated material on 3 of 40 against 0 for the adapter. Records:
  `nebius-judge.json`, `nebius-judge-mistral.json`.
- **OpenRouter** (`ft-mistral`, `ft-hf`): a three-model panel (GLM-5.2, DeepSeek-V4-Flash,
  Nemotron-3-Ultra) made 900 judge calls over 300 saved replies across 17 routed providers for $0.443342;
  `mistralai/ministral-3b-2512` scored the same 300 diffs at 0/300 material leaks and 300/300 kinds for
  $0.01175 of the $15 credit; and `openai/gpt-5-mini` judged 370 base and tuned rows for the Tavily check.
  Records: `openrouter-judge-panel.json`, `openrouter-reviews.json`.
- **Firecrawl** (`ft-hf`): 17 provider pages across 6 credential kinds built a 30-diff claim-level
  grounding eval with 60 judge calls: core rotate-or-revoke 30/30, rotation mechanics 25/30, strict
  every-claim 0/30, for 44 credits. Record: `firecrawl-grounding.json`.
- **Lovable** (`ft-hf`): the live Secret Review Arena at <https://secret-review-arena.lovable.app>, with a
  24-diff base-versus-tuned arena, a browser linter, and the fourteen-track scorecard. Record: `lovable.md`.
- **White Circle** (`ft-hf`): 480 sampled reviews scored against the credential-kind policy, and those
  verdicts were the reward of a 3-epoch offline GRPO run. Reward moved from 0.5433 to 0.6767 on 300
  held-out diffs, and the probes record where the policy misses verbatim leaks. Records:
  `whitecircle-grpo.json`, `whitecircle-probes.json`.
- **Hugging Face Hub**: the base checkpoints, datasets, adapters, the fourteen per-track Spaces and the
  portfolio Space.
- **Halo**: the training framework, and every patch, recipe and harness added here.

Two platforms are used as verification, not as best-use tracks: **Tavily** (94 pages, 82 new versus
Firecrawl, 185 base and 185 tuned replies judged for $3.053667) and **Daytona** (45 isolated sandboxes,
exact counts on every shard, $0.001552 estimated).

## Limits

- One GPU type is measured end to end. H100 has a single confirmation point; B200 and B300 are not run.
- The largest batch at 1k was probed at 16 and 20 and not above 20; the same applies upward at each
  sequence length, where the next step up was probed and failed.
- The recipe covers text rows. It does not train the vision tower, and image batches are not exercised.
- The 3.03x point is an allocator effect at 130 of 141 GiB, and the writeup says so rather than folding it
  into a headline as if it were kernel throughput.
