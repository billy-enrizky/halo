"""Sample several completions per prompt and write the offline-GRPO row shape (``prompt`` + ``completions``).

    python competition/companion/secret_review/generate_completions.py \
        --limit 200 --n 4 --temperature 0.8 --out competition/data/secret-review/wc-rows.jsonl

``scripts/before_training/score_offline_grpo.py`` fills the ``rewards`` column from a training YAML's reward
terms, and ``scripts/training/grpo/offline.py`` trains on the result. That path needs no rollout server, so it
runs in the training image alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = "competition/data/secret-review/train.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--revision", default="")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--n", type=int, default=4, help="completions per prompt")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--out", default="competition/data/secret-review/wc-rows.jsonl")
    args = parser.parse_args()

    import torch  # noqa: PLC0415 - only available in the Halo image
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines()][: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision or None)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision or None,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True) for row in rows
    ]
    # One entry per (prompt, sample), so a batch is a flat slice and the grouping happens on write.
    flat = [(index, prompts[index]) for index in range(len(prompts)) for _ in range(args.n)]
    collected: dict[int, list[str]] = {index: [] for index in range(len(prompts))}
    for offset in range(0, len(flat), args.batch):
        chunk = flat[offset : offset + args.batch]
        inputs = tokenizer([prompt for _, prompt in chunk], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = out[:, inputs["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for (index, _), text in zip(chunk, texts, strict=True):
            collected[index].append(text)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row, (index, prompt) in zip(rows, [(i, prompts[i]) for i in range(len(prompts))], strict=True):
            messages = [m for m in row["messages"] if m["role"] != "assistant"]
            fh.write(
                json.dumps(
                    {
                        "prompt": messages,
                        "completions": [[{"role": "assistant", "content": text}] for text in collected[index]],
                    }
                )
                + "\n"
            )
    print(json.dumps({"rows": len(rows), "per_row": args.n, "path": str(out_path)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
