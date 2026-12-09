# opt-inkling on the official reference row: flat, within noise

The opt-inkling branch was originally measured with `competition/bench/compare_muse.py`, a custom
four-optimizer-step FineWeb-Edu harness. That harness reported a 1.0335x geometric mean. The participant
package's official row, `inkling2-mini-sft-lora-1gpu`, now exists and is the measurement the track uses:
one H200, 25 optimizer steps, three repeats per side, UltraChat, LoRA r16 on attention.

## Official result

| Point | Base tokens/s/GPU | Fused tokens/s/GPU | Speedup |
| --- | ---: | ---: | ---: |
| 1k, batch 1 | 1,196.0 | 1,206.3 | 1.0086x |
| 2k, batch 1 | 2,200.3 | 2,213.8 | 1.0062x |
| 4k, batch 1 | 2,682.9 | 2,683.6 | 1.0002x |
| 8k, batch 1 | 2,754.1 | 2,757.2 | 1.0011x |

The geometric mean of the four batch-1 points is 1.0040x, from 2,099.9 to 2,108.4 tokens/s/GPU.
`compare.py` reports **gain 1.0 with zero points outside noise** and `pass: true`. The fused head is correct,
but it is not a step-time win on the official row.

The largest-batch, 16k and 32k official points were not measured in this run. The custom harness's
largest-batch ratios, and its 16k memory saving, are not official numbers.

## The custom harness is a negative, not the submission

`compare_muse.py` with `examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml` used four optimizer steps and a
FineWeb-Edu slice. It reported 1.0335x over nine points, including 1.0464x at 8k batch 1. The official
25-step UltraChat row reports 1.0011x at the same 8k batch-1 shape. The difference is the harness and the
data, not a real step-time gain. The custom 1.0335x must not be cited as the track result.

The real useful effect of the patch is memory: on the custom recipe the fused head lowered peak allocation at
16,384 tokens from 131.30 to 95.62 GiB, a 35.68 GiB reduction. That is a memory result, and it is recorded in
`inkling-parity-4096.json`, not a speed claim.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --points 1024x1,2048x1,4096x1,8192x1 --repeats 3 \
  --root /mnt/halo/inkling-official --out /mnt/halo/inkling-official/run
```

The official record is `competition/results/inkling-official-4pt.json`. The custom harness and its records
remain in the branch as the negative result.

## Track status

The official row is flat, within noise. The opt-inkling track has no credible first-place thesis on the
official protocol, so it is recorded as a blocked/negative entry rather than a claimed speedup. The other six
optimization entries keep their full official sweeps and positive geometric means.
