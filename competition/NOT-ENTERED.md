# opt-nemotron is not entered

This branch is the negative result, not a submission. The TF32 scan is 1.14x on the scan at 8,192 tokens and
1.19x at 32,768, but the full 8x H200 EP8 LoRA step moves 1.30 to 1.29 s (1.008x): the scan is not the
binding cost of the whole step, and the optimizer, EP collectives and MoE dominate the rest. The fused head
is already the family default.

The patch is `halo/models/families/nemotron_h.py` (`_scan_tf32`, gated on `HALO_NEMOTRON_SCAN_TF32`). The
one-layer and full-step probes are `competition/results/nemotron-scan-probe.json` and
`competition/results/nemotron-full-step-probe.json`. The writeup is
`competition/results/NEMOTRON-SCAN-NEGATIVE.md`.

A credible entry would need a fused scan kernel or an expert-GEMM change with a measured full-step gain. The
track is recorded as blocked in `competition/results/TRACK-BLOCKERS.md` on the `work` branch. This branch has
no `competition/submission.yaml` because a 1.008x full-step probe with no sweep cannot win the track and a
shallow entry would not be honest.
