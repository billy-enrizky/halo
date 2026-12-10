## Track

- Track: opt-hf
- Model: `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

The base commit already routes Qwen3-4B through Liger's fused linear cross-entropy whenever the config asks for
it. Its own log says so:

```
Applying Liger Kernel for qwen3: {'rope': True, 'cross_entropy': False,
  'fused_linear_cross_entropy': True, 'rms_norm': True, 'swiglu': True}
```

So this branch does not add the fused capability. It adds a **shape decision**. The Liger stack's fixed kernel
cost is a constant per step, so at a batch-1 short sequence it exceeds the logits plane the fused head removes.
Above a cutoff the fused path wins again. The policy takes the native head at 1,024 tokens under any backend and
at 2,048 under FlashAttention-3, where the attention no longer hides the non-attention share.

## Result

Both sides run the recipe as written, with Liger at its base-commit default (on). Nothing is disabled on either
side. 1x H200, LoRA r16 on attention, FlashAttention-3, exact FineWeb-Edu rows tokenized with Qwen3's tokenizer,
30 optimizer steps per launch with throughput counted over steps 6 to the end, three launches per side.

| seq | batch | base (s) | head (s) | ratio |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.18125 | 0.16028 | 1.1308x |
| 2,048 | 1 | 0.16458 | 0.15542 | 1.0589x |
| 4,096 | 1 | 0.18653 | 0.17292 | 1.0787x |
| 8,192 | 1 | 0.32458 | 0.33028 | 0.9827x |
| 16,384 | 1 | 0.63917 | 0.64569 | 0.9899x |
| 32,768 | 1 | 1.26958 | 1.28472 | 0.9882x |
| 1,024 | 16 | 0.58958 | 0.58931 | 1.0005x |
| 2,048 | 8 | 0.59250 | 0.59639 | 0.9935x |
| 4,096 | 4 | 0.61056 | 0.61820 | 0.9876x |
| 8,192 | 2 | 0.63458 | 0.63958 | 0.9922x |
| 16,384 | 2 | 1.32347 | 1.32208 | 1.0011x |

Geometric mean over the eleven points: **1.0175x**. Five points are above 1.0 and six are below. The wins land
where the policy is active and the losses are small where it is not.

## What the official kit says

Run from a clean clone of this branch on the track's own reference row, `qwen3-4b-sft-lora-1gpu`, with three
repeats per side:

```
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,609.3             2,634.0    1.000       9.3      10.2  all seven ok
seq 2k, batch 1                    5,242.6             5,253.3    1.000      10.4      10.4  all seven ok
seq 4k, batch 1                   10,248.1            10,480.7    1.000      12.5      12.5  all seven ok
gain (geometric mean over 3 of 3 points): 1.000 (+0.0%, 0 points outside noise)
```

**The policy is a wash on the official row.** That is the honest reading and it is recorded rather than hidden.
Record: `competition/results/qwen-kit-verify.json`.

## Peak memory

Matches on both sides at every measured shape except the two smallest, where the head uses *more*: 13.66 against
10.58 GiB at 1,024 batch 1, and 19.71 against 13.54 at 2,048. Turning Liger off also turns off its fused head,
which is what was saving the plane. The 32,768 batch-1 base point does **not** run out of memory: it completes at
1.26958 s with a 102.4 GiB peak, the same as the head. There is no base-OOM result here.

## Withdrawn numbers

Two earlier figures on this branch are kept only as labelled attributions. **1.3816x** compared against the
native head with the whole Liger stack off; the reference already carries that stack. **4.5190x** compared
against the branch's earlier SDPA pin. Neither is the reference gain.

## Methodology note

An earlier version of this measurement used one fresh container per point per side and took the last logged step
time. Two problems made it unusable: the same configuration measured 0.175 s in one container and 0.135 s in
another, and at 4,096 tokens the policy is inactive so both sides run identical code yet measured a 5 percent
apart. The table above uses 30 steps per launch with throughput counted over steps 6 to the end, three launches
per side, which is the kit's own convention.

## Parity

Under FlashAttention-3 at 4,096 and 8,192 tokens the loss deltas are 0.0000005 and 0.0000002, the LoRA-gradient
cosines 0.9999895295591547 and 0.9999938731566251, over 288 trainable tensors. The policy changes which kernel
computes the loss, not the objective. Record: `competition/results/qwen-fa3-parity.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn flash_attention_3 \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

The harness runs both sides the same way and no longer forces `--use_liger_kernel=false` on the base side, so
this is the reference shape. The kit verification is:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3 --points 1024x1,2048x1,4096x1
```

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Liger Kernel 0.8.4 fused linear cross-entropy
- `HuggingFaceFW/fineweb-edu` sample-10BT

## Platforms used

- **Modal**: every run, the two exhaustive sweeps and the kit verification, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named above.
- **Halo**: the framework, and the shape policy, harness and parity probe added here.

## Limits

The reference-shape gain is 1.0175x over eleven points and six of them regress. On the track's own reference row
the policy measures 1.000x through the official kit, so the honest summary is that this branch is a shape policy
of marginal value on one recipe and neutral on the official one. It is not a new kernel and it claims no memory
win; at the two smallest shapes it allocates more. One GPU type (H200) and one seed are measured, and
FlashAttention-3 is Hopper-specific.
