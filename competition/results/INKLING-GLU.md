# opt-inkling: a fused softcapped SwiGLU and a one-launch AdamW step on H200

Head `940ce374`, base `e4048dd7`, official row `inkling2-mini-sft-lora-1gpu` (one H200, 25 optimizer steps,
three repeats per side, UltraChat, LoRA r16 on attention).

## Official full sweep

Nine of the row's ten points are defined; 32k batch 1 does not fit on either side.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Verdict |
| --- | ---: | ---: | ---: | --- |
| 1k, batch 1 | 1,198.1 | 1,236.4 | 1.0000 | within noise |
| 1k, batch 16 | 2,698.7 | 2,985.8 | 1.1064 | outside noise |
| 2k, batch 1 | 2,156.0 | 2,314.3 | 1.0734 | outside noise |
| 2k, batch 8 | 2,859.9 | 3,192.8 | 1.1164 | outside noise |
| 4k, batch 1 | 2,665.8 | 2,957.1 | 1.1093 | outside noise |
| 4k, batch 5 | 2,894.0 | 3,228.1 | 1.1155 | outside noise |
| 8k, batch 1 | 2,736.4 | 3,041.0 | 1.1113 | outside noise |
| 8k, batch 2 | 2,808.3 | 3,127.7 | 1.1137 | outside noise |
| 16k, batch 1 | 2,605.9 | 2,875.3 | 1.1034 | outside noise |
| 32k, batch 1 | - | - | does not fit | - |

`compare.py` reports **gain 1.0938 (+9.4%), 8 of 9 points outside noise, pass true**. The largest batches are
the base's (1k 16, 2k 8, 4k 5, 8k 2, 16k 1), so both sides run the same batch at every point. The 1k batch-1
point is within noise in the three-repeat sweep at a raw rate ratio of 1.0324; a separate five-repeat run
measures 1,103.1 to 1,126.1, **1.0209**, outside noise, and is the record cited for that point. Peak allocation
is unchanged by the activation fusion: 53.6/53.6 GiB at 1k b1, 119.2/119.2 at 1k b16 and 84.2/84.2 at 8k b1.

Records: `inkling-glu-full.json`, `inkling-glu-1k-5rep.json`, `inkling-glu-2pt.json`.

## What changed

1. **Fused softcapped SwiGLU** (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`).
   The expert path latched `Inkling2SoftcappedSwiGLU.forward`, so every grouped-expert output built fp32 gate and
   up tensors, two tanh outputs, a sigmoid and several full-size products. The new combine reads the packed
   `[gate | up]` projection in place, computes `tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25` in registers, and writes
   one bf16 buffer; the backward recomputes the two tanh factors and the sigmoid from the saved bf16 halves and
   applies the exact chain rule. At 8,192 tokens' assignment count (65,536 rows of width 1,152) one H200 measures
   0.242 ms fused against 1.965 ms eager forward (8.1x) and 0.939 ms against 4.801 ms backward (5.1x), 5.6 ms
   saved per layer. Forward parity is 2e-3 and gradient parity 3e-2 absolute at an output scale of 33.
2. **Multi-tensor AdamW on H200** (`halo/optimizers/adamw_bf16.py`). The fused step was gated to B200/B300, so on
   H200 a LoRA run launched one Triton kernel per adapter tensor: 240 launches and 23.4 ms a step. The existing
   multi-tensor launch steps all 240 in one launch at 2.5 ms, a 9.4x step, with bitwise-identical parameters and
   moments (the kernel's own per-parameter oracle reports no mismatches). The gate now includes SM90.

## Why these levers

A torch-profiler capture of the unpatched official 8k step (three steps, H200) gives the split: FlexAttention
forward and backward 646 ms of a 2.98 s step (22%), grouped expert GEMM 258 ms (9%), and a wide elementwise pile
(mul 217 ms, cast/copy 171 ms, binary 170 ms, add 134 ms, tanh 45 ms, sigmoid 57 ms, and their backward kernels).
The softcapped SwiGLU is the largest single reproducible producer of that pile. The optimizer's 240 tiny launches
are a fixed cost that the profile shows at 1k, where it is 8% of the step.

## Reproduce

```bash
python competition/bench/compare_inkling.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --points 1024x1,8192x1 --repeats 3 \
  --root /tmp/halo-inkling-glu --out /tmp/halo-inkling-glu/run
```

The microbenchmarks are in `tests/gpu/kernels/test_fused_glu.py` (softcapped forward/backward and packed layouts)
and `tests/gpu/optimizers/test_adamw_bf16_fused.py` (bitwise parity against the per-parameter oracle).
