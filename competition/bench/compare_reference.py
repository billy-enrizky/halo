#!/usr/bin/env python
"""Neutral entry point for the generic paired-launch reference harness."""

from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("compare_muse.py")), run_name="__main__")
