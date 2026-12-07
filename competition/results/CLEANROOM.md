# Clean-room eval verification

The branch's manifest eval command was executed from a fresh public clone.

- Date: 2026-12-07
- Platform: Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
- Hardware: 1x H200
- Source: `https://github.com/billy-enrizky/halo` at `ft-hf` `69bfda7f9a2e35fc736cea5b17eee78e267635b0`
- Command: `python competition/companion/secret_review/eval.py --tag qwen-clean --limit 2 --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --adapter billyenrizky/qwen3-4b-secret-review`
- Result: 2 of 2 rows answered, material leak 0, named kind 1.0, rotate 1.0.
- Record: `cleanroom-eval-qwen.json` (summary only; the two raw replies are not committed).
