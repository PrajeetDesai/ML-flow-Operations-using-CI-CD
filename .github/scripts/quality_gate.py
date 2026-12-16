"""CI quality gate: the selected model's test F1 must reach a minimum.

Usage:
    python .github/scripts/quality_gate.py --scores artifacts/reports/training/scores.json --min-f1 0.90

Exit codes: 0 passed, 1 below the minimum, 2 the scores file is missing or unreadable.
Writes a GitHub Actions annotation (an error on failure, a notice when it passes) and a line to the
job summary when one exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path


def add_to_summary(text: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when the selected model's test F1 is below a minimum.")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--min-f1", type=float, required=True)
    args = parser.parse_args(argv)

    try:
        scores = json.loads(args.scores.read_text(encoding="utf-8"))
        model, f1 = str(scores["selected_model"]), float(scores["test"]["f1"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"::error title=Model quality gate::Cannot read {args.scores}: {exc}")
        return 2

    line = f"Selected model: {model}, test F1 {f1:.6f} (minimum {args.min_f1})"
    print(line)
    if f1 < args.min_f1:
        print(f"::error title=Model quality gate::{model} has test F1 {f1:.6f}, below the minimum {args.min_f1}")
        add_to_summary(f"**Model quality gate: FAILED.** {line}")
        return 1
    print(f"::notice title=Model quality gate::passed: {line}")
    add_to_summary(f"**Model quality gate: passed.** {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
