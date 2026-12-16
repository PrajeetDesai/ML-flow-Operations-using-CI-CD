"""Data validation reports: JSON for automation, Markdown for people."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from mlops_core.data.validation import ValidationReport


@dataclass(frozen=True)
class ReportPaths:
    json: Path
    markdown: Path


def _number(value: Any) -> float | None:
    """Plain float rounded for display; NaN/inf become None so the JSON stays valid."""
    value = float(value)
    return round(value, 6) if math.isfinite(value) else None


def profile_columns(frame: pd.DataFrame) -> list[dict[str, Any]]:
    profile = []
    for name in frame.columns:
        series = frame[name]
        entry: dict[str, Any] = {
            "column": str(name),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique()),
        }
        if is_numeric_dtype(series) and not is_bool_dtype(series) and series.notna().any():
            entry.update(
                min=_number(series.min()),
                max=_number(series.max()),
                mean=_number(series.mean()),
                std=_number(series.std()),
            )
        profile.append(entry)
    return profile


def class_distribution(frame: pd.DataFrame, target: str | None) -> dict[str, int]:
    if not target or target not in frame.columns:
        return {}
    counts = frame[target].value_counts(dropna=False).sort_index()
    return {str(label): int(count) for label, count in counts.items()}


def build_report(
    validation: ValidationReport,
    frame: pd.DataFrame,
    *,
    target: str | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine validation results, dataset metadata and a column profile into one report."""
    results = validation.to_dict()
    return {
        "dataset": results.pop("dataset"),
        "status": results.pop("status"),
        "passed": results.pop("passed"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **results,
        "metadata": dict(metadata),
        "target_column": target,
        "target_distribution": class_distribution(frame, target),
        "column_profile": profile_columns(frame),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


_METADATA_LABELS = {"size_bytes": "Size (bytes)", "sha256": "SHA-256"}


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    return str(value).replace("|", "\\|")


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Data Validation Report: {report['dataset']}",
        "",
        f"**Status:** {report['status'].upper()}  ",
        f"**Generated (UTC):** {report['generated_at']}",
        "",
        "## Dataset",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Rows | {report['n_rows']} |",
        f"| Columns | {report['n_columns']} |",
    ]
    for key, value in report.get("metadata", {}).items():
        label = _METADATA_LABELS.get(key, key.replace("_", " ").capitalize())
        lines.append(f"| {label} | {_cell(value)} |")

    lines += ["", "## Checks", "", "| Check | Status | Result |", "|---|---|---|"]
    for check in report["checks"]:
        lines.append(f"| {check['name']} | {check['status'].upper()} | {_cell(check['message'])} |")

    problems = [check for check in report["checks"] if check["status"] != "passed"]
    if problems:
        lines += ["", "## Issue details", ""]
        for check in problems:
            lines += [
                f"### {check['name']} ({check['status'].upper()})",
                "",
                "```json",
                json.dumps(check["details"], indent=2, default=_json_default),
                "```",
                "",
            ]

    distribution = report.get("target_distribution") or {}
    if distribution:
        total = sum(distribution.values())
        lines += [
            "",
            f"## Target distribution (`{report.get('target_column')}`)",
            "",
            "| Class | Rows | Share |",
            "|---|---|---|",
        ]
        for label, count in distribution.items():
            lines.append(f"| {label} | {count} | {count / total:.1%} |")

    lines += [
        "",
        "## Column profile",
        "",
        "| Column | Type | Missing | Unique | Min | Max | Mean | Std |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for col in report["column_profile"]:
        lines.append(
            "| " + " | ".join(
                _cell(col.get(key))
                for key in ("column", "dtype", "missing", "unique", "min", "max", "mean", "std")
            ) + " |"
        )
    return "\n".join(lines) + "\n"


def write_validation_report(report: Mapping[str, Any], output_dir: str | Path, stem: str) -> ReportPaths:
    """Write ``<stem>.json`` and ``<stem>.md`` into ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = ReportPaths(json=output_dir / f"{stem}.json", markdown=output_dir / f"{stem}.md")

    paths.json.write_text(
        json.dumps(report, indent=2, default=_json_default, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    paths.markdown.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return paths
