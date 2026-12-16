"""Check that the datasets the pipeline just produced are byte-identical to the versions in dvc.lock.

CI regenerates the data on clean Linux and Windows machines, so this shows that the data stages are
reproducible across operating systems: the files are written as UTF-8 with LF line endings and exact
float text, read back with an exact float parser, and the split and scaling are deterministic. If a
file differed, DVC would report changed data whenever the project moved to another machine.

Usage (from the project root, after the ingest and preprocess stages ran):
    python .github/scripts/check_dvc_data.py

Exit codes: 0 reproduced, 1 a dataset differs from dvc.lock, 2 a file or its dvc.lock entry is missing.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("data/raw/wine.csv", "data/processed/train.csv", "data/processed/test.csv")


def lock_hashes(lock_file: Path) -> dict[str, str]:
    """Output path -> MD5 of its bytes, as DVC 3 records it."""
    lock = yaml.safe_load(lock_file.read_text(encoding="utf-8"))
    return {out["path"]: out["md5"] for stage in lock["stages"].values() for out in stage.get("outs", [])}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(argv[0]) if argv else PROJECT_ROOT
    try:
        expected = lock_hashes(root / "dvc.lock")
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        print(f"::error title=DVC data check::Cannot read dvc.lock: {exc}")
        return 2

    status = 0
    rows = ["| Dataset | dvc.lock MD5 | Produced MD5 | Result |", "|---|---|---|---|"]
    for path in DATASETS:
        file = root / path
        if path not in expected or not file.is_file():
            print(f"::error title=DVC data check::{path} is missing (in dvc.lock or on disk)")
            return 2
        produced = md5(file)
        if produced == expected[path]:
            result = "identical"
        else:
            result, status = "DIFFERENT", 1
            print(
                f"::error title=DVC data check::{path} differs from dvc.lock (MD5 {produced}, expected "
                f"{expected[path]}): the pipeline does not reproduce the tracked data on this platform"
            )
        print(f"{path}: {result} ({produced})")
        rows.append(f"| {path} | {expected[path][:12]} | {produced[:12]} | {result} |")

    if status == 0:
        print(f"::notice title=DVC data check::All {len(DATASETS)} datasets are byte-identical to dvc.lock")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("### Data reproduced against dvc.lock\n\n" + "\n".join(rows) + "\n\n")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
