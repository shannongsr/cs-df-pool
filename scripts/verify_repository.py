#!/usr/bin/env python3
"""Check release structure, configuration, and checkpoint integrity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "pyproject.toml",
    "configs/main.yaml",
    "data/README.md",
    "checkpoints/manifest.json",
    "artifacts/README.md",
    "cs_df_pool/decision/df_pool.py",
]


def main() -> int:
    missing = [item for item in REQUIRED if not (ROOT / item).exists()]
    if missing:
        for item in missing:
            print(f"[FAIL] missing {item}")
        return 1
    result = subprocess.run(
        [sys.executable, "-m", "cs_df_pool", "verify-checkpoints"], cwd=ROOT, check=False
    )
    if result.returncode:
        return result.returncode
    print("Repository structure verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
