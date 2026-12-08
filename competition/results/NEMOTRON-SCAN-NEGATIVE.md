> The official 25-step, three-repeat sweep of the `nemotron-3.5-lightning-sft-lora-ep8` row
> measures 1.0182x over the points both sides fit. This page records the earlier 4-step probe;
> the full result is in `competition/results/NEMOTRON-RESULTS.md`.

# opt-nemotron: the TF32 scan does not transfer to the full step

The Mamba scan is the documented bottleneck of Nemotron-3.5-Lightning: `agent-docs/models/nemotron-h.md` puts
the Mamba layers at 58.0% of the tower's forward and backward at 8,192 tokens per rank, and the scan's fp32
contractions run at about 69 TFLOP/s against 1,400 TFLOP/s in bf16. TF32 keeps every operand and every state
fp32 while the contractions use tensor cores, so it looked like the cheapest real lever.

## One-layer probe, 1x H200, synthetic Lightning-shaped inputs

`competition/results/nemotron-scan-probe.json` times one `_grouped_chunk_scan` forward and backward and checks
the output, state and gradient against the fp32 path.

| Tokens | Chunk | fp32 ms | TF32 ms | Scan speedup | Output rel L2 | State rel L2 | Grad rel L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,024 | 128 | 2.98 | 2.73 | 1.089x | 6.7e-5 | 2.9e-4 | 3.7e-4 |
| 8,192 | 128 | 13.52 | 11.88 | 1.138x | 1.6e-4 | 3.9e-4 | 4.9e-4 |
| 32,768 | 128 | 55.56 | 46.70 | 1.190x | 4.7e-5 | 3.6e-4 | 3.6e-4 |

Chunk 64 reaches 1.23x at 8,192 but is 0.978x at 1,024 and is not a safe choice for the sweep.

## Full step, 8x H200, EP8 LoRA, 8,192 tokens, 4 steps

`competition/results/nemotron-full-step-probe.json` runs the same recipe on the base commit and on the branch
with `HALO_NEMOTRON_SCAN_TF32=1` around the scan's contractions.

| Side | Step seconds | Loss | Peak GiB |
| --- | --- | --- | --- |
| Base | 1.30 | 2.043 | 116.3 |
| Head | 1.29 | 2.043 | 116.3 |

The full step moves 1.008x, inside noise. The doc's 58% is the tower's forward+backward share, not the step's:
the LoRA optimizer, the EP collectives and the MoE dominate the rest, and the scan's matmuls are a small part
of that step at this shape. The lever does not justify the ~$100 a full 1k-32k sweep would cost, so the track
is not entered.

The patch is `_scan_tf32` in `halo/models/families/nemotron_h.py`, gated on `HALO_NEMOTRON_SCAN_TF32`. It is
kept on this branch as the negative result, not as a submission.
