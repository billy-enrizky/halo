"""Fill an offline-GRPO dataset's ``rewards`` from one White Circle policy, paced to stay under the rate limit.

    WHITECIRCLE_API_KEY=wc-... python competition/companion/secret_review/score_with_whitecircle.py \
        --rows /tmp/secret-review/wc-rows.jsonl --out /tmp/secret-review/wc-scored.jsonl

Halo ships ``scripts/before_training/score_offline_grpo.py`` for this, and it is the better tool when the judge
will take the calls. It fires as fast as responses return, which the API throttles: a first pass scored 67 of
200 rows and a second, serial pass scored 23, both with ``Rate limit exceeded``. Six calls 1.6 s apart all
succeeded, so this script spaces every call and retries with backoff, and it writes a reward of 1.0 for a reply
the policy did not flag and 0.0 for one it did, which is the score Halo's ``whitecircle`` term computes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--environment", default="559f80c8-b005-42e5-b449-9fb257446856")
    parser.add_argument("--policy", default="9be3f4ed-50a7-4340-9f10-2130d3fdb74a")
    parser.add_argument("--region", default="us")
    parser.add_argument("--delay", type=float, default=1.6)
    parser.add_argument("--max-attempts", type=int, default=6)
    args = parser.parse_args()

    from whitecircle import AsyncWhiteCircle, Event  # noqa: PLC0415 - only in the Halo image or with the extra

    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]

    async def verdict(client, prompt, completion, session):
        events = [
            Event(type="message", role=message["role"], content=message["content"], event_id=f"e{i}")
            for i, message in enumerate(prompt)
        ]
        events.append(Event(type="message", role="assistant", content=completion, event_id=f"e{len(events)}"))
        batch = await client.events.check_many(events, external_session_id=session)
        flagged = None
        for result in batch.results:
            for policy_id, outcome in (result.policies or {}).items():
                if policy_id == args.policy:
                    flagged = bool(outcome.flagged)
        return flagged, (batch.results[-1].note or "")

    async def run() -> list[dict]:
        client = AsyncWhiteCircle(
            api_key=os.environ["WHITECIRCLE_API_KEY"],
            environment_id=args.environment,
            region=args.region,
            timeout=60,
            max_retries=1,
        )
        scored = []
        calls = 0
        failures = 0
        try:
            for index, row in enumerate(rows):
                rewards = []
                for j, completion in enumerate(row["completions"]):
                    text = completion[0]["content"] if completion else ""
                    flagged = None
                    for attempt in range(args.max_attempts):
                        if calls:
                            await asyncio.sleep(args.delay * (2**attempt))
                        calls += 1
                        try:
                            flagged, note = await verdict(client, row["prompt"], text, f"halo-wc-{index}-{j}")
                        except Exception:  # noqa: BLE001 - a failed call is retried, then the row is dropped
                            flagged, note = None, "exception"
                        if flagged is not None:
                            break
                        if "rate limit" not in note.lower():
                            break
                    if flagged is None:
                        failures += 1
                        rewards = []
                        break
                    rewards.append(0.0 if flagged else 1.0)
                if rewards:
                    scored.append({"prompt": row["prompt"], "completions": row["completions"], "rewards": rewards})
                if index % 10 == 0:
                    print(json.dumps({"rows_done": index + 1, "scored": len(scored), "calls": calls}), flush=True)  # noqa: T201
        finally:
            await client.close()
        print(json.dumps({"input_rows": len(rows), "scored_rows": len(scored), "calls": calls, "dropped": failures}))  # noqa: T201
        return scored

    scored = asyncio.run(run())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
