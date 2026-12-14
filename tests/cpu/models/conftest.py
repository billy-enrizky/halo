"""Local CPU-test shim: the Halo package initializer dispatches hub kernels and cannot introspect torch on macOS.

Set HALO_CPU_TEST_STUB_PACKAGE=1 to import ``halo`` submodules without running ``halo/__init__.py``. The Halo image
runs the same tests without the variable and uses the real package.
"""

from __future__ import annotations

import os
import pathlib
import sys
import types

if os.environ.get("HALO_CPU_TEST_STUB_PACKAGE") == "1" and "halo" not in sys.modules:
    root = pathlib.Path(__file__).resolve().parents[3]
    package = types.ModuleType("halo")
    package.__path__ = [str(root / "halo")]
    sys.modules["halo"] = package
