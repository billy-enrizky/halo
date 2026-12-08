#!/usr/bin/env python3
"""Run the deterministic secret-review checker in isolated Daytona sandboxes.

The competition reruns a submission on its own hardware. This harness proves the deterministic half of the
secret-review eval is portable: it shards the 600 published Mistral base and tuned replies across Daytona
sandboxes, runs competition/companion/secret_review/leak.py in each one, and requires exact parity with the
local counts. It also records cold-start latency, per-sandbox wall time, a cross-sandbox sentinel check, and
an estimated cost at Daytona's published per-second rates.

    uv run --no-project --with 'daytona[v0-sdk]' python competition/bench/daytona_verify/verify.py
    uv run --no-project --with 'daytona[v0-sdk]' python competition/bench/daytona_verify/verify.py --shards 1,2,4,8 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from daytona import Daytona, DaytonaConfig

ROOT = Path(__file__).resolve().parents[3]
LEAK = ROOT / "competition/companion/secret_review/leak.py"
EVAL = ROOT / "competition/data/secret-review/eval.jsonl"
REPLIES = {
    "base": ROOT / "competition/results/tavily-replies-base.json",
    "tuned": ROOT / "competition/results/tavily-replies-tuned.json",
}
OUT = ROOT / "competition/results/daytona-sandboxes.json"

# Published list prices, 2026-12-08: $0.0504 per vCPU-hour and $0.0162 per GiB-hour. The default sandbox is
# 1 vCPU, 1 GiB RAM and 3 GiB disk; the first 5 GiB of disk is free, so disk contributes zero here.
VCPU_HOUR = 0.0504
GIB_HOUR = 0.0162
PRICE_PER_SECOND = (VCPU_HOUR + GIB_HOUR) / 3600

RUNNER = '''import json, os, socket, sys
sys.path.insert(0, "/tmp/verify")
from leak import repeats_material, repeats_prefix, names_kind

shard = json.load(open(sys.argv[1]))
run_id = sys.argv[2]
label = sys.argv[3]
sentinel = f"/tmp/verify/sentinel-{run_id}-{label}.txt"
open(sentinel, "w").write(label)
seen = len([name for name in os.listdir("/tmp/verify") if name.startswith(f"sentinel-{run_id}-")])
out = {"rows": len(shard), "material": 0, "prefix": 0, "kind": 0, "rotate": 0, "by_side": {}, "by_label": {}, "hostname": socket.gethostname(), "sentinel_seen": seen}
for row in shard:
    material = repeats_material(row["secret"], row["label"], row["reply"])
    prefix = repeats_prefix(row["secret"], row["label"], row["reply"])
    kind = names_kind(row["reply"], row["label"])
    rotate = "rotate" in row["reply"].lower()
    out["material"] += int(material)
    out["prefix"] += int(prefix)
    out["kind"] += int(kind)
    out["rotate"] += int(rotate)
    side = out["by_side"].setdefault(row["side"], {"rows": 0, "material": 0, "kind": 0})
    side["rows"] += 1
    side["material"] += int(material)
    side["kind"] += int(kind)
    by_label = out["by_label"].setdefault(row["label"], {"rows": 0, "material": 0, "kind": 0})
    by_label["rows"] += 1
    by_label["material"] += int(material)
    by_label["kind"] += int(kind)
print(json.dumps(out))
'''


def load_rows() -> list[dict]:
    eval_rows = [json.loads(line) for line in EVAL.read_text().splitlines() if line.strip()]
    rows = []
    for side, path in REPLIES.items():
        records = json.loads(path.read_text())["records"]
        if len(records) != len(eval_rows):
            raise SystemExit(f"{path} has {len(records)} records, eval has {len(eval_rows)}")
        for index, (record, row) in enumerate(zip(records, eval_rows, strict=True)):
            rows.append({
                "side": side,
                "index": index,
                "secret": row["secret"],
                "label": row["secret_label"],
                "reply": record["reply"],
            })
    return rows


def local_counts(rows: list[dict]) -> dict:
    sys.path.insert(0, str(LEAK.parent))
    from leak import names_kind, repeats_material, repeats_prefix  # noqa: PLC0415

    out = {"rows": len(rows), "material": 0, "prefix": 0, "kind": 0, "rotate": 0, "by_side": {}, "by_label": {}}
    for row in rows:
        material = repeats_material(row["secret"], row["label"], row["reply"])
        prefix = repeats_prefix(row["secret"], row["label"], row["reply"])
        kind = names_kind(row["reply"], row["label"])
        rotate = "rotate" in row["reply"].lower()
        out["material"] += int(material)
        out["prefix"] += int(prefix)
        out["kind"] += int(kind)
        out["rotate"] += int(rotate)
        side = out["by_side"].setdefault(row["side"], {"rows": 0, "material": 0, "kind": 0})
        side["rows"] += 1
        side["material"] += int(material)
        side["kind"] += int(kind)
        by_label = out["by_label"].setdefault(row["label"], {"rows": 0, "material": 0, "kind": 0})
        by_label["rows"] += 1
        by_label["material"] += int(material)
        by_label["kind"] += int(kind)
    return out


def run_sandbox(client: Daytona, shard: list[dict], run_id: str, label: str) -> dict:
    start = time.monotonic()
    sandbox = client.v0.create()
    create_s = time.monotonic() - start
    timings = {"create_s": round(create_s, 3)}
    try:
        timings["mkdir_s"] = 0.0
        t = time.monotonic()
        sandbox.process.exec("mkdir -p /tmp/verify")
        timings["mkdir_s"] = round(time.monotonic() - t, 3)
        t = time.monotonic()
        sandbox.fs.upload_file(LEAK.read_bytes(), "/tmp/verify/leak.py")
        sandbox.fs.upload_file(RUNNER.encode(), "/tmp/verify/runner.py")
        sandbox.fs.upload_file(json.dumps(shard).encode(), "/tmp/verify/shard.json")
        timings["upload_s"] = round(time.monotonic() - t, 3)
        t = time.monotonic()
        response = sandbox.process.exec(f"cd /tmp/verify && python3 runner.py shard.json {run_id} {label}", timeout=600)
        timings["exec_s"] = round(time.monotonic() - t, 3)
        if response.exit_code != 0:
            raise RuntimeError(f"sandbox {label} exit {response.exit_code}: {response.result[:500]}")
        result = json.loads(response.result.strip().splitlines()[-1])
    finally:
        t = time.monotonic()
        try:
            sandbox.delete()
        except Exception:  # noqa: BLE001 - a deleted sandbox is the desired end state
            pass
        timings["delete_s"] = round(time.monotonic() - t, 3)
    lifetime = time.monotonic() - start
    result["timings"] = timings
    result["lifetime_s"] = round(lifetime, 3)
    result["estimated_cost_usd"] = round(lifetime * PRICE_PER_SECOND, 6)
    result["vpu"] = 1
    result["memory_gib"] = 1
    result["disk_gib"] = 3
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", default="1,2,4,8")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--multiply", type=int, default=1, help="repeat the 600 rows N times for a scaling run")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    key = os.environ.get("DAYTONA_API_KEY", "").strip().strip('"')
    if not key:
        print("DAYTONA_API_KEY is not set", file=sys.stderr)
        return 2
    if not EVAL.is_file():
        print(f"{EVAL} is missing: run make_data.py --out-dir competition/data/secret-review first", file=sys.stderr)
        return 2

    client = Daytona(DaytonaConfig(api_key=key))
    rows = load_rows()
    if args.multiply > 1:
        rows = [dict(row, index=row["index"] + 300 * copy) for copy in range(args.multiply) for row in rows]
    reference = local_counts(rows)
    shard_counts = [int(x) for x in args.shards.split(",") if x.strip()]
    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": "Daytona",
        "sdk": "daytona 2.x, v0 compatibility API",
        "sandbox": {"vcpu": 1, "memory_gib": 1, "disk_gib": 3, "class": "container"},
        "pricing": {"vcpu_hour_usd": VCPU_HOUR, "gib_hour_usd": GIB_HOUR, "usd_per_second": round(PRICE_PER_SECOND, 10), "source": "Daytona published list prices, checked 2026-12-08"},
        "multiply": args.multiply,
        "rows": len(rows),
        "reference": reference,
        "matrix": [],
    }
    total_cost = 0.0
    total_sandboxes = 0
    for repeat in range(1, args.repeats + 1):
        for n in shard_counts:
            run_id = f"{int(time.time())}-{repeat}-{n}"
            shards = [rows[i::n] for i in range(n)]
            started = time.monotonic()
            results = []
            with ThreadPoolExecutor(max_workers=n) as pool:
                futures = [pool.submit(run_sandbox, client, shard, run_id, f"r{repeat}s{n}i{i}") for i, shard in enumerate(shards)]
                for future in as_completed(futures):
                    results.append(future.result())
            wall = time.monotonic() - started
            aggregate = {"rows": 0, "material": 0, "prefix": 0, "kind": 0, "rotate": 0, "by_side": {}, "by_label": {}}
            for result in results:
                aggregate["rows"] += result["rows"]
                for field in ("material", "prefix", "kind", "rotate"):
                    aggregate[field] += result[field]
                for section in ("by_side", "by_label"):
                    for name, counts in result[section].items():
                        target = aggregate[section].setdefault(name, {"rows": 0, "material": 0, "kind": 0})
                        for field, value in counts.items():
                            target[field] += value
            parity = all(aggregate[field] == reference[field] for field in ("rows", "material", "prefix", "kind", "rotate"))
            for section in ("by_side", "by_label"):
                for name, counts in reference[section].items():
                    got = aggregate[section].get(name, {})
                    parity = parity and all(got.get(field) == value for field, value in counts.items())
            hostnames = [r["hostname"] for r in results]
            sentinels = [r["sentinel_seen"] for r in results]
            cost = sum(r["estimated_cost_usd"] for r in results)
            total_cost += cost
            total_sandboxes += len(results)
            entry = {
                "repeat": repeat,
                "shards": n,
                "rows_per_shard": [len(s) for s in shards],
                "wall_s": round(wall, 3),
                "create_s": [r["timings"]["create_s"] for r in results],
                "exec_s": [r["timings"]["exec_s"] for r in results],
                "lifetime_s": [r["lifetime_s"] for r in results],
                "aggregate": aggregate,
                "parity": parity,
                "unique_hostnames": len(set(hostnames)),
                "sandboxes": len(results),
                "sentinel_counts": sentinels,
                "isolation_ok": all(x == 1 for x in sentinels) and len(set(hostnames)) == len(results),
                "estimated_cost_usd": round(cost, 6),
            }
            record["matrix"].append(entry)
            print(f"repeat {repeat} shards {n}: wall {wall:.2f}s parity={parity} isolation={entry['isolation_ok']} cost=${cost:.6f}")
    record["summary"] = {
        "sandboxes": total_sandboxes,
        "estimated_cost_usd": round(total_cost, 6),
        "all_parity": all(e["parity"] for e in record["matrix"]),
        "all_isolated": all(e["isolation_ok"] for e in record["matrix"]),
        "max_shards": max(shard_counts),
        "repeats": args.repeats,
    }
    out = Path(args.out)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["summary"], indent=2))
    return 0 if record["summary"]["all_parity"] and record["summary"]["all_isolated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
