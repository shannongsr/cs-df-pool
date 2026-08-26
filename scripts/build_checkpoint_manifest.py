#!/usr/bin/env python3
"""Build a deterministic manifest for the bundled checkpoints."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = ROOT / "checkpoints"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    for path in sorted(CHECKPOINT_ROOT.glob("*/*.pt")):
        rows.append({
            "experiment": path.parent.name,
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    payload = {
        "schema_version": 1,
        "generated": date.today().isoformat(),
        "checkpoint_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "checkpoints": rows,
    }
    output = CHECKPOINT_ROOT / "manifest.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)} with {len(rows)} records.")


if __name__ == "__main__":
    main()
