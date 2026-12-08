# Daytona: isolated replay of the deterministic secret-review check

Daytona is listed as a credit partner in the live participant guide. The live best-use table on 2026-12-08
has no Daytona row, so this is not claimed as a best-use track. It is a reproducible-verification result:
the deterministic half of the secret-review eval runs unchanged in isolated Daytona sandboxes, and the
counts match the local record exactly.

## What ran

- Input: the 300 held-out Mistral-Small base replies and the 300 tuned replies already published at
  `billyenrizky/mistral-secret-review-replies`, 600 replies total.
- Checker: `competition/companion/secret_review/leak.py`, the same eight-character material test,
  retired prefix test and kind-term table the submission uses.
- Sandbox: Daytona default container, 1 vCPU, 1 GiB RAM, 3 GiB disk; SDK `daytona` 2.x through the v0
  compatibility API.
- Matrix: 1, 2, 4 and 8 shards, three repeats each, 45 sandboxes total. A second scaling run used 60000
  rows (100 repetitions of the 600 real rows) and 30 sandboxes.
- Isolation check: every sandbox wrote a sentinel file and listed the sentinels visible in its own
  `/tmp/verify`. A shared filesystem would show more than one.

## Result

| Run | Sandboxes | Shards | Repeats | Parity | Isolation | Estimated cost |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Real rows, 600 | 45 | 1, 2, 4, 8 | 3 | 45/45 exact | 45/45 | $0.001552 |
| Stress rows, 60000 | 30 | 1, 2, 4, 8 | 2 | 30/30 exact | 30/30 | $0.001669 |

The exact local counts every sandbox had to reproduce:

| Field | Value |
| --- | ---: |
| Rows | 600 |
| Repeated material | 2 (both in base; tuned 0) |
| Retired 12-character prefix test | 75 |
| Named the specific kind | 477 (base 177, tuned 300) |
| Says rotate | 600 |

The retired prefix test fires 75 times on 600 replies even though only 2 replies repeat any random secret
material. That is the same false-positive mode the writeup documents, and it is why the submitted metric
uses the eight-character material test.

## Wall time

At 600 rows the checker itself is milliseconds and sandbox cold start dominates: the 1-shard runs took 1.34
to 1.87 s, and the 8-shard runs took 2.37 to 3.14 s including eight parallel creates. At 60000 rows the
8-shard run was 4.06 s against 5.31 s for one shard in repeat one, with upload and cold start still
dominating. Sharding does not buy wall time at this scale; it buys isolation and exact replay. The stress
run is the evidence that the harness scales to a larger corpus without changing a count.

## Reproduce

```bash
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
python competition/bench/daytona_verify/verify.py --shards 1,2,4,8 --repeats 3
python competition/bench/daytona_verify/verify.py --multiply 100 --shards 1,2,4,8 --repeats 2 \
  --out competition/results/daytona-stress.json
```

`DAYTONA_API_KEY` is required. The records are `competition/results/daytona-sandboxes.json` and
`competition/results/daytona-stress.json`. Prices used for the estimate are Daytona's published list prices
on 2026-12-08: $0.0504 per vCPU-hour and $0.0162 per GiB-hour, billed per second; the first 5 GiB of disk
is free, so the 3 GiB root disk contributes zero.
