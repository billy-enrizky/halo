# The Halo-side change, as a patch

The `opt-nemotron` entry replaces the Mamba mixer's eager selective scan with a fused Triton scan. The change is
one wrapper, one family route, and a vendored Apache-2.0 kernel set. It is 5,545 inserted lines across 14 files,
of which 5,347 are the vendored mamba-ssm 2.3.2.post1 kernels; the Halo-owned code is 49 lines in
`halo/kernels/nemotron_scan.py` and 111 changed lines in `halo/models/families/nemotron_h.py`.

## What breaks without it

The reference scan is a chain of elementwise kernels. The profile measured it at 516.39 ms of 3,064.29 ms of
step kernel time, 16.85 percent, with 76 percent of that scan in elementwise work. The step is correct, but
every layer pays the launch chain twice per step.

## The change

- `halo/kernels/mamba_ssm/` (new, vendored): the mamba-ssm 2.3.2.post1 Triton SSD scan, chunk state, state
  passing and BMM kernels, Apache 2.0, with imports rewritten so Halo does not depend on the package.
- `halo/kernels/nemotron_scan.py` (new, 49 lines): one entry point, `fused_ssd_scan`, that takes the mixer's
  tensors and returns the scan output. It refuses a layout it does not own.
- `halo/models/families/nemotron_h.py` (+111/-31): routes a single-document mixer (`layout is None`) through
  the fused scan and leaves multi-document `seq_idx` batches on the reference path.
  `HALO_NEMOTRON_FUSED_SCAN=0` restores the reference path.

## Why it is safe

- The fused path is keyed by `layout is None`. A packed multi-document batch keeps the reference path, which
  is the path where the kernel has no tested segment boundary.
- The one-block probe matches the reference within output relative L2 3.0e-3 and gradient relative L2 2.5e-4
  to 6.7e-3 before the path is enabled by default.
- The full-step sweep passes finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean on
  every repeat.
- Peak allocation is lower at every large-batch point, so the change does not buy speed with memory.
- The vendored code is isolated under `halo/kernels/mamba_ssm/`; removing the directory and the wrapper
  restores the reference path with no other edits.

## Verify

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The record is `competition/results/nemotron-fused-scan-sweep.json` and the 8k A/B is
`competition/results/nemotron-fused-scan-8k-ab.json`.
