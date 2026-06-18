#!/usr/bin/env python3
"""Preflight: Python version, RAM, optional GPU, TimesFM import."""

from __future__ import annotations

import platform
import sys


def main() -> int:
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")

    try:
        import psutil  # optional

        mem = psutil.virtual_memory()
        print(f"RAM: {mem.total / 1e9:.1f} GB total, {mem.available / 1e9:.1f} GB available")
    except ImportError:
        print("Install psutil for RAM checks: pip install psutil")

    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("PyTorch not installed (required for TimesFM torch backend)")

    try:
        import timesfm  # noqa: F401

        print("TimesFM: OK")
    except ImportError:
        print("TimesFM: NOT installed")
        print("  Clone https://github.com/google-research/timesfm")
        print("  pip install -e .[torch,xreg]")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
