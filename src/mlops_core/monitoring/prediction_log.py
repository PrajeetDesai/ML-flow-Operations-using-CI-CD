"""The prediction log: every prediction the API serves, kept as the input of monitoring.

One JSON Lines file per UTC day (``predictions-YYYY-MM-DD.jsonl``), one record per predicted sample:

    {"timestamp": "2026-12-14T15:30:00.123+00:00", "request_id": "...", "model_name": "wine-classifier",
     "model_version": "5", "model_alias": "champion", "features": {"alcohol": 14.23, ...},
     "prediction": 0, "probabilities": {"0": 0.9997, "1": 0.0003, "2": 0.0}}

Writing appends each request's records with a single ``write`` on a file opened in append mode, so
records from concurrent requests and worker processes do not interleave. Reading never fails on a
bad record: lines that are not JSON objects are counted and skipped.

No Evidently import here: the API uses this module.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

FILE_PREFIX = "predictions-"
FILE_SUFFIX = ".jsonl"
METADATA_COLUMNS = ("timestamp", "request_id", "model_name", "model_version", "model_alias")


def log_file_name(day: datetime) -> str:
    return f"{FILE_PREFIX}{day.astimezone(timezone.utc):%Y-%m-%d}{FILE_SUFFIX}"


def prediction_records(
    *,
    rows: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    probabilities: Sequence[Mapping[str, float]],
    model_name: str,
    model_version: str,
    model_alias: str | None,
    request_id: str,
    timestamp: datetime | None = None,
) -> list[dict[str, Any]]:
    """One log record per predicted sample of a request."""
    stamp = (timestamp or datetime.now(timezone.utc)).isoformat(timespec="milliseconds")
    return [
        {
            "timestamp": stamp,
            "request_id": request_id,
            "model_name": model_name,
            "model_version": model_version,
            "model_alias": model_alias,
            "features": dict(row),
            "prediction": int(label),
            "probabilities": dict(probs),
        }
        for row, label, probs in zip(rows, labels, probabilities, strict=True)
    ]


class PredictionLogWriter:
    """Appends prediction records to the day's log file in ``directory``."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def write(self, records: Iterable[Mapping[str, Any]], *, now: datetime | None = None) -> Path:
        """Append the records; returns the file written. Raises OSError if the log cannot be written."""
        data = "".join(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n" for record in records)
        path = self.directory / log_file_name(now or datetime.now(timezone.utc))
        if not data:
            return path
        payload = data.encode("utf-8")
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
            descriptor = os.open(path, flags, 0o644)
            try:
                written = 0
                while written < len(payload):
                    written += os.write(descriptor, payload[written:])
            finally:
                os.close(descriptor)
        return path


@dataclass
class PredictionLog:
    """Records read from prediction log files, flattened to one row per sample."""

    frame: pd.DataFrame
    files: list[Path] = field(default_factory=list)
    unreadable_records: int = 0


def _flatten(record: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {key: record.get(key) for key in METADATA_COLUMNS}
    features = record.get("features")
    if isinstance(features, Mapping):
        row.update(features)
    row["prediction"] = record.get("prediction")
    probabilities = record.get("probabilities")
    if isinstance(probabilities, Mapping):
        values = [value for value in probabilities.values() if isinstance(value, int | float) and not isinstance(value, bool)]
        row["confidence"] = max(values) if values else None
        for label, value in probabilities.items():
            row[f"probability_{label}"] = value
    return row


def read_log_files(paths: Iterable[str | Path]) -> PredictionLog:
    """Read prediction log files (JSON Lines); bad lines are counted, not fatal."""
    rows: list[dict[str, Any]] = []
    unreadable = 0
    files = [Path(path) for path in paths]
    for path in files:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    unreadable += 1
                    continue
                if not isinstance(record, dict):
                    unreadable += 1
                    continue
                rows.append(_flatten(record))
    return PredictionLog(frame=pd.DataFrame(rows), files=files, unreadable_records=unreadable)


def log_files(directory: str | Path, since: datetime | None = None) -> list[Path]:
    """The directory's daily log files, oldest first; with ``since``, only days from that date on."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    first_day = f"{FILE_PREFIX}{since.astimezone(timezone.utc):%Y-%m-%d}{FILE_SUFFIX}" if since else ""
    return sorted(
        path for path in directory.glob(f"{FILE_PREFIX}*{FILE_SUFFIX}") if path.is_file() and path.name >= first_day
    )


def read_prediction_log(directory: str | Path, *, days: int | None = None, now: datetime | None = None) -> PredictionLog:
    """Records logged in the last ``days`` days (all records when ``days`` is None).

    Records outside the window are dropped; records whose timestamp cannot be read are kept, so
    monitoring can report them as invalid.
    """
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days) if days else None
    log = read_log_files(log_files(directory, since))
    if since is not None and not log.frame.empty:
        stamps = pd.to_datetime(log.frame["timestamp"], errors="coerce", utc=True, format="ISO8601")
        log.frame = log.frame[stamps.isna() | (stamps >= since)].reset_index(drop=True)
    return log
