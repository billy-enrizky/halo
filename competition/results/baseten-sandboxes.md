# Baseten Sandboxes: live evidence

The live test passes against the real Baseten Sandboxes service. Four sandboxes were created, exercised and
deleted. The console still shows $100.00 of Sandboxes credits and $0.00 used, so the work was fully covered.

- Backend: `halo/environments/sandbox/baseten.py`
- Live test: `tests/cpu/environments/test_sandbox_baseten.py::test_live_baseten_sandbox_runs_programs`
- Run: 2026-12-06 21:03-21:17 EST

## Headline

| Question | Answer |
| --- | --- |
| Does the live test pass? | Yes. `1 passed in 5.17s`; 16.25 s wall including imports. |
| What did it cost? | Under $0.0015. The sandbox lived about 5 s at $0.2154/hour active, and the console rounds the bucket to $0.00 used. |
| Is the backend real end to end? | Yes: token, create, runner upload, four process calls, delete, all HTTP 200/201/202 against `api.baseten.co` and `*.b10.co`. |

## What the backend does on the wire

`BasetenSandbox` is a `SandboxExecutor`; a session creates one microVM on first use and deletes it on close.
Every call is one run of an in-sandbox program runner, so run, write_file, read_file and list_files are all
`POST /process` calls.

| # | Call | Where | When |
| --- | --- | --- | --- |
| 1 | `POST /v1/token` with `{"scopes":["sandboxes"]}` | `api.baseten.co` | First call, cached 90 minutes |
| 2 | `POST /v1/sandboxes/instances` | `api.baseten.co` | First use of a session |
| 3 | `PUT {sandbox.url}/filesystem/.../halo_program_runner.py` | sandbox runtime | Once per sandbox |
| 4 | `PUT {sandbox.url}/filesystem/.../halo_runner_request.json` | sandbox runtime | Every call |
| 5 | `POST {sandbox.url}/process` | sandbox runtime | Every call |
| 6 | `DELETE /v1/sandboxes/instances/{name}` | `api.baseten.co` | Session close or `atexit` |

Defaults that set the cost and the limits (`halo/environments/sandbox/baseten.py`):

- `image="baseten/base-image:latest"`, `cpu=2`, `idle_ttl="10m"`, `max_concurrency=10`.
- `isolated = False`: Baseten's API has no setting that blocks a sandbox's outbound network, so the backend
  is for trusted synthetic environments, not untrusted code.
- The observed record was 4,096 MB, so this account caps memory at 4 GB per sandbox.
- The runner runs the session's program as an unprivileged session user.

## Live test

```bash
export BASETEN_API_KEY=...
export HALO_BASETEN_LIVE=1
python -m pytest tests/cpu/environments/test_sandbox_baseten.py -k live -v -s
```

Output: `test_live_baseten_sandbox_runs_programs PASSED`, `1 passed in 5.17s`, 16.25 s wall.

The test runs a program with stdin, writes and reads a file, and forces a timeout, all inside the Baseten
microVM, then deletes it.

## Halo async GRPO over Sandboxes

`halo launch ... --halo-rollout-backend baseten` sets `HALO_SANDBOX_BACKEND=baseten`, so an async GRPO run can
put environment code execution on Sandboxes while the trainer runs on GPU capacity. A two-step smoke config
was validated against `HaloArgumentParser` and the flag path was confirmed with a host dry run. The GPU
trainer cost is outside the Baseten grant, so the smoke was not launched and no training number depends on it.

## Limits

- 10 sandboxes per organization.
- No network isolation (`isolated = False`).
- The base image is Alpine with Python 3.12 and bash, but no gcc or g++.
- A 10-minute idle TTL.
