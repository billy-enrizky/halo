#!/usr/bin/env python3
"""Fetch the published Mistral base and tuned replies used by the Tavily judge.

    python competition/bench/tavily_grounding/fetch_replies.py
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[3]
REPO = "billyenrizky/mistral-secret-review-replies"
FILES = {"base": "eval-mistral-base.json", "tuned": "eval-mistral-tuned.json"}

for side, name in FILES.items():
    source = hf_hub_download(REPO, name, repo_type="dataset", token=os.environ.get("HF_TOKEN"))
    target = ROOT / f"competition/results/tavily-replies-{side}.json"
    shutil.copyfile(source, target)
    print(target)
