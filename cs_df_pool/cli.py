"""Small, dependency-light command-line interface for the release artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable

from cs_df_pool import __version__


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = REPOSITORY_ROOT / "checkpoints"
MANIFEST_PATH = CHECKPOINT_ROOT / "manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records() -> Iterable[Dict[str, object]]:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return payload["checkpoints"]


def verify_checkpoints() -> int:
    failures = []
    records = list(_records())
    for record in records:
        path = REPOSITORY_ROOT / str(record["path"])
        if not path.is_file():
            failures.append(f"missing: {record['path']}")
            continue
        if path.stat().st_size != int(record["bytes"]):
            failures.append(f"size mismatch: {record['path']}")
            continue
        if _sha256(path) != record["sha256"]:
            failures.append(f"SHA-256 mismatch: {record['path']}")
    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}")
        return 1
    total = sum(int(record["bytes"]) for record in records)
    print(f"Verified {len(records)} checkpoints ({total / 1048576:.2f} MiB).")
    return 0


def stage_checkpoints(force: bool = False) -> int:
    destinations = {
        "historical_vic": REPOSITORY_ROOT / "results" / "reproducibility",
        "historical_nsw": REPOSITORY_ROOT / "results" / "gateC_nsw" / "reproducibility",
        "vic_2024_5min": REPOSITORY_ROOT / "results" / "gateR3_5min" / "reproducibility",
    }
    copied = 0
    for record in _records():
        source = REPOSITORY_ROOT / str(record["path"])
        destination_dir = destinations[str(record["experiment"])]
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / source.name
        if destination.exists() and not force:
            if destination.is_file() and _sha256(destination) == record["sha256"]:
                continue
            raise FileExistsError(
                f"Refusing to overwrite {destination}. Use --force only after checking the file."
            )
        shutil.copy2(source, destination)
        copied += 1
    print(f"Staged {copied} checkpoint files under results/.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cs-df-pool",
        description="Utilities for the CS-DF-Pool reproducibility artifact.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="Show the repository's canonical experiment groups.")
    subparsers.add_parser("verify-checkpoints", help="Verify checkpoint sizes and SHA-256 hashes.")
    stage = subparsers.add_parser(
        "stage-checkpoints", help="Copy bundled checkpoints into the runtime results tree."
    )
    stage.add_argument("--force", action="store_true", help="Replace conflicting staged files.")
    args = parser.parse_args()

    if args.command == "info":
        print("CS-DF-Pool reproducibility artifact")
        print("  historical_vic: primary 2017-2021 half-hourly experiment")
        print("  historical_nsw: regional replication")
        print("  vic_2024_5min: two-component five-minute robustness experiment")
        return
    if args.command == "verify-checkpoints":
        raise SystemExit(verify_checkpoints())
    if args.command == "stage-checkpoints":
        raise SystemExit(stage_checkpoints(force=args.force))
