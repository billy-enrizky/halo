# Patch: Mistral Small 4 on FlashAttention-3 with the fused wrapper head

## Files

- `examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml`: `attn_implementation: flash_attention_3`.
- `halo/models/families/mistral3.py`: the wrapper-level fused forward added by the branch.
- `competition/bench/compare_mistral.py`: the paired harness.
- `competition/results/mistral-fa3-s*.json`: the eleven judged records.

## Before and after

Before, the recipe pinned SDPA, which is not Halo's Hopper default, and the wrapper head built the 131,072-wide plane every step. After, the recipe runs FlashAttention-3 on both sides and the fused head removes the plane. The same-recipe nine-point geomean moves from 1.0451x to 1.0507x, and against the SDPA reference the FA3 head is 1.2252x end to end. The long shapes carry it: 32,768 batch 1 fits at 7.9687 s where the SDPA head took 29.3875 s, and 16,384 x2 fits at 7.7113 s where SDPA took 29.2500 s.

## Apply and test

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

## Expected result

The nine points give 1.0507x, and the 8k step is 4.1137 s base and 3.9200 s head. The 32,768 batch-1 base OOMs while the head fits at 7.9687 s.

## Limit

FlashAttention-3 is Hopper-only, and the short batch-1 points are slower than SDPA in absolute terms. The end-to-end geomean uses the SDPA baseline recorded for the prior recipe; the same-recipe table is the same-job measurement. Parity under FA3 is measured on the 24B mistral3 sibling, where both forwards fit one H200.
