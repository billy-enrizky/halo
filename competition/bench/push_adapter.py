"""Publish a trained adapter, so a job's /tmp output survives the job.

    HF_TOKEN=... python competition/bench/push_adapter.py /tmp/whitecircle-kind-offline billyenrizky/qwen3-4b-wc-kind
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main() -> int:
    folder, repo = sys.argv[1], sys.argv[2]
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type="model")
    print({"repo": repo, "files": sorted(p.name for p in Path(folder).glob("*"))})  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
