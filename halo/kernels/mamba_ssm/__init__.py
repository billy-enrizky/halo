"""Vendored mamba-ssm Triton SSD kernels (Apache 2.0, state-spaces/mamba 2.3.2.post1).

Only the scan path used at the grouped Nemotron-H Mamba boundary is vendored: ssd_combined, ssd_chunk_scan,
ssd_chunk_state, ssd_state_passing, ssd_bmm, work/softplus helpers. The package import paths are rewritten to
halo.kernels.mamba_ssm. See the upstream LICENSE; the files keep their original copyright headers.
"""
