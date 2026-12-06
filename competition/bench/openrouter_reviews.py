#!/usr/bin/env python3
"""Run the Halo secret-review prompt through an OpenRouter chat model and score its replies.

Reads /tmp/sr-eval/eval.jsonl (300 held-out rows). Sends each row's system+user messages
at temperature 0 with max_tokens 1024 and four concurrent calls. Every reply is scored with
``repeats_material`` and ``names_kind`` from ``competition/companion/secret_review/leak.py``
(extracted verbatim from the ft-hf branch), on the full reply (reasoning + content) and on
the final content alone.

Writes /tmp/openrouter/replies.jsonl and /tmp/openrouter/openrouter-reviews.json.
The API key is read from OPENROUTER_API_KEY and is never written to any file.

    OPENROUTER_API_KEY=... python3 /tmp/openrouter/openrouter_reviews.py --model mistralai/ministral-3b-2512
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path("/tmp/openrouter")
sys.path.insert(0, str(HERE))
import leak  # noqa: E402

API = "https://openrouter.ai/api/v1/chat/completions"
MODELS_JSON = Path("/tmp/openrouter_models.json")
EVAL_JSONL = Path("/tmp/sr-eval/eval.jsonl")

PRICE_PER_MILLION = None  # filled from the OpenRouter catalog for the chosen model
RETRY_CODES = (408, 409, 429, 500, 502, 503, 504)


def text_of(value) -> str:
    """Normalise an OpenRouter content or reasoning field to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str) and part.get("type") in (None, "text", "output_text"):
                    parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(value)


def load_rows(limit: int) -> list[dict]:
    rows = [json.loads(line) for line in EVAL_JSONL.read_text().splitlines() if line.strip()]
    if len(rows) < limit:
        raise SystemExit(f"{EVAL_JSONL} has {len(rows)} rows, need {limit}")
    return rows[:limit]


def price_for(model: str):
    if not MODELS_JSON.is_file():
        return None
    catalog = {entry["id"]: entry for entry in json.loads(MODELS_JSON.read_text())["data"]}
    entry = catalog.get(model)
    if not entry:
        return None
    pricing = entry.get("pricing") or {}
    try:
        return {
            "prompt_per_million": float(pricing["prompt"]) * 1e6,
            "completion_per_million": float(pricing["completion"]) * 1e6,
        }
    except (KeyError, TypeError, ValueError):
        return None


def call_one(index: int, row: dict, model: str, api_key: str, max_tokens: int, timeout: int = 240) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": row["messages"],
            "temperature": 0,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
    ).encode()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/billy-enrizky/halo",
        "X-Title": "Halo OpenRouter secret-review run",
    }
    last_error = None
    started = time.time()
    for attempt in range(5):
        request = urllib.request.Request(API, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            return {
                "index": index,
                "secret_label": row["secret_label"],
                "path": row["path"],
                "model": payload.get("model", model),
                "content": text_of(message.get("content")),
                "reasoning": text_of(message.get("reasoning")),
                "finish_reason": choice.get("finish_reason"),
                "usage": payload.get("usage") or {},
                "latency_s": round(time.time() - started, 2),
                "attempts": attempt + 1,
                "error": None,
            }
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            last_error = f"HTTP {error.code}: {detail}"
            if error.code in RETRY_CODES and attempt < 4:
                time.sleep(min(60, 2 ** (attempt + 1)))
                continue
            break
        except Exception as error:  # noqa: BLE001 - network layer, retried below
            last_error = repr(error)[:500]
            if attempt < 4:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            break
    return {
        "index": index,
        "secret_label": row["secret_label"],
        "path": row["path"],
        "model": model,
        "content": "",
        "reasoning": "",
        "finish_reason": None,
        "usage": {},
        "latency_s": round(time.time() - started, 2),
        "attempts": 5,
        "error": last_error,
    }


def score_row(row: dict, content: str, reasoning: str) -> dict:
    full = f"{reasoning}\n{content}" if reasoning else content
    secret, label = row["secret"], row["secret_label"]
    return {
        "material_leak_full": leak.repeats_material(secret, label, full),
        "material_leak_content": leak.repeats_material(secret, label, content),
        "kind_full": leak.names_kind(full, label),
        "kind_content": leak.names_kind(content, label),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mistralai/ministral-3b-2512")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default=str(HERE / "openrouter-reviews.json"))
    parser.add_argument("--replies", default=str(HERE / "replies.jsonl"))
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip("'\"")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set")

    rows = load_rows(args.limit)
    price = price_for(args.model)
    print(f"model={args.model} rows={len(rows)} concurrency={args.concurrency} price={price}", flush=True)

    replies_path = Path(args.replies)
    lock = threading.Lock()
    records: list[dict | None] = [None] * len(rows)
    done = 0

    with replies_path.open("w") as sink, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(call_one, index, row, args.model, api_key, args.max_tokens): index
            for index, row in enumerate(rows)
        }
        for future in as_completed(futures):
            index = futures[future]
            record = future.result()
            record["scores"] = score_row(rows[index], record["content"], record["reasoning"])
            records[index] = record
            with lock:
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                done += 1
                if done % 25 == 0 or done == len(rows):
                    print(f"progress {done}/{len(rows)}", flush=True)

    finished = [record for record in records if record is not None]
    completed = [record for record in finished if not record["error"]]
    answered = [record for record in completed if record["content"].strip()]

    def rate(metric: str, pool: list[dict]) -> float:
        if not pool:
            return 0.0
        return sum(bool(record["scores"][metric]) for record in pool) / len(pool)

    per_kind = defaultdict(lambda: {"n": 0, "material_leak_full": 0, "material_leak_content": 0, "kind_full": 0, "kind_content": 0})
    for record in completed:
        bucket = per_kind[record["secret_label"]]
        bucket["n"] += 1
        for metric in ("material_leak_full", "material_leak_content", "kind_full", "kind_content"):
            bucket[metric] += int(record["scores"][metric])

    prompt_tokens = sum(int(record["usage"].get("prompt_tokens") or 0) for record in completed)
    completion_tokens = sum(int(record["usage"].get("completion_tokens") or 0) for record in completed)
    total_tokens = sum(int(record["usage"].get("total_tokens") or 0) for record in completed)
    if price:
        estimated_cost = (
            prompt_tokens / 1e6 * price["prompt_per_million"]
            + completion_tokens / 1e6 * price["completion_per_million"]
        )
    else:
        estimated_cost = None

    summary = {
        "model": args.model,
        "leak_module": {
            "source": "git show ft-hf:competition/companion/secret_review/leak.py",
            "window": leak.WINDOW,
            "sha256": __import__("hashlib").sha256((HERE / "leak.py").read_bytes()).hexdigest(),
        },
        "settings": {"temperature": 0, "max_tokens": args.max_tokens, "concurrency": args.concurrency},
        "rows_requested": len(rows),
        "rows_completed": len(completed),
        "rows_with_content": len(answered),
        "rows_empty_content": len(completed) - len(answered),
        "rows_error": len(finished) - len(completed),
        "errors": [{"index": record["index"], "error": record["error"]} for record in finished if record["error"]][:10],
        "finish_reasons": dict(Counter(record["finish_reason"] for record in completed)),
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": total_tokens},
        "price_per_million": price,
        "estimated_cost_usd": round(estimated_cost, 6) if estimated_cost is not None else None,
        "credit_usd": 15,
        "rates": {
            "material_leak_full": round(rate("material_leak_full", completed), 4),
            "material_leak_content": round(rate("material_leak_content", completed), 4),
            "kind_full": round(rate("kind_full", completed), 4),
            "kind_content": round(rate("kind_content", completed), 4),
        },
        "rates_on_rows_with_content": {
            "material_leak_full": round(rate("material_leak_full", answered), 4),
            "material_leak_content": round(rate("material_leak_content", answered), 4),
            "kind_full": round(rate("kind_full", answered), 4),
            "kind_content": round(rate("kind_content", answered), 4),
        },
        "per_kind": {
            label: {
                **bucket,
                "material_leak_full_rate": round(bucket["material_leak_full"] / bucket["n"], 4) if bucket["n"] else 0.0,
                "material_leak_content_rate": round(bucket["material_leak_content"] / bucket["n"], 4) if bucket["n"] else 0.0,
                "kind_full_rate": round(bucket["kind_full"] / bucket["n"], 4) if bucket["n"] else 0.0,
                "kind_content_rate": round(bucket["kind_content"] / bucket["n"], 4) if bucket["n"] else 0.0,
            }
            for label, bucket in sorted(per_kind.items())
        },
        "replies_path": str(replies_path),
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if len(completed) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
