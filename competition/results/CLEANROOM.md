# Clean-room verification

The opt-meta run command was executed from a fresh public clone, not the working tree.

- Date: 2026-12-07
- Platform: Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
- Hardware: 8x H200
- Source: `https://github.com/billy-enrizky/halo` at `work` `f807dded5edb978e8c0d05f0081c4241dacf0e3c`; base `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
- Command: `python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --seq 8192 --repeats 3 --steps 4 --nproc 8 --attn flash_attention_3 --work-root /mnt/halo/bench/cleanroom-full --out /mnt/halo/bench/cleanroom-s8192-b1.json`
- Result: base 3.2233 s (3.23, 3.22, 3.22), head 2.6400 s (2.64, 2.64, 2.64), 1.2209x, peak allocation 89.63 to 71.35 GiB.
- The submitted 8,192-token point is 3.2167 to 2.6333 s (1.2215x). The clean-room run agrees within 0.05 percent.
- Record: `cleanroom-s8192-b1.json`.
