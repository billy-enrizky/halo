# Mistral gradient parity at 1,024 tokens

Measured 2026-12-07 on one H200 with the Halo 1.3.0 Hopper image, `sdpa`, LoRA r16 on
q/k/v/o, and the same `mistral3` wrapper patch. The 24B checkpoint is
`mistralai/Mistral-Small-3.1-24B-Instruct-2503` at revision
`6422280d08bb8453a133c022ef110d6fdef41559`; it fits one H200, so both forwards and both
backwards ran in one process.

| Quantity | Native head | Fused head |
| --- | --- | --- |
| Loss | 1.8651939630508423 | 1.8651939630508423 |
| Peak allocated | 55.3876 GiB | 55.6689 GiB |
| LoRA gradient norm | 8.762496 | 8.769890 |

Across 320 trainable tensors the gradient cosine is **0.9999555383280586** and the maximum
absolute delta is **0.0021605677902698517**. The loss delta is exactly 0. The source record is
`competition/results/mistral-gradient-parity-1024.json`.

The 119B public checkpoint's loss parity is recorded in
`competition/results/mistral-public-checkpoint.json`; this probe closes the gradient-parity gap
on the same wrapper architecture.
