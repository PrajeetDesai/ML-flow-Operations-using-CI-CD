"""Train a model and promote it if it beats the champion: ingest -> preprocess -> train -> promote.

The Docker Compose `trainer` job runs this; it works locally too. With DVC, `dvc repro` followed by
`python scripts/model_registry.py promote` does the same.

Usage (from the project root; the MLflow tracking server must be running):
    python scripts/train_and_promote.py
    python scripts/train_and_promote.py --config configs/config.yaml

Exit codes: 0 = a new version was trained and registered, then promoted or (not better) left as the
candidate; otherwise the exit code of the step that failed (see run_ingestion.py, run_preprocessing.py,
run_training.py and model_registry.py).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    ("ingestion", "run_ingestion.py"),
    ("preprocessing", "run_preprocessing.py"),
    ("training", "run_training.py"),
)
PROMOTED, CHAMPION_KEPT = 0, 1  # exit codes of `model_registry.py promote`


def run_script(script: str, args: Sequence[str]) -> int:
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args]
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a model and promote it if it beats the champion.")
    parser.add_argument("--config", type=Path, help="YAML config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)
    config_args = ["--config", str(args.config)] if args.config else []

    for name, script in STEPS:
        print(f"==> {name}", flush=True)
        code = run_script(script, config_args)
        if code != 0:
            print(f"==> {name} failed with exit code {code}; stopping", file=sys.stderr, flush=True)
            return code

    print("==> promotion", flush=True)
    code = run_script("model_registry.py", [*config_args, "promote"])
    if code == PROMOTED:
        print("==> done: the new version is now the champion", flush=True)
        return 0
    if code == CHAMPION_KEPT:
        print("==> done: the champion was kept (the new version is not better)", flush=True)
        return 0
    print(f"==> promotion failed with exit code {code}", file=sys.stderr, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
