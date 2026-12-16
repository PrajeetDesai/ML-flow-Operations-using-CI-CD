"""Incoming ("current") data for monitoring: load it and check every row against the data contract.

The current data is the API's prediction log or a file (CSV, Parquet or JSON Lines) with the 13
feature columns and, optionally, ``prediction``, ``confidence``, ``model_version`` and ``timestamp``
columns (``scripts/predict.py`` writes such files).

Bad data does not stop monitoring. Each row is checked against ``configs/schemas/wine.yaml``
(present, numeric, finite, within bounds), predictions against the model's classes and confidences
against [0, 1]. Problems are counted per column; feature drift uses only rows whose features are all
valid, and prediction monitoring only those whose prediction is valid too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_core.data.io import load_dataset
from mlops_core.data.schema import DatasetSchema
from mlops_core.monitoring.prediction_log import METADATA_COLUMNS, PredictionLog, read_log_files

PREDICTION = "prediction"
CONFIDENCE = "confidence"
MAX_INVALID_EXAMPLES = 1000


class MonitoringDataError(ValueError):
    """The data cannot be monitored at all (missing or unreadable file, missing feature columns)."""


@dataclass
class CurrentData:
    """Checked current data.

    ``rows`` holds every row read (features as numbers, NaN where a value is missing or unusable);
    ``valid`` the rows whose features all meet the contract; ``raw`` the rows exactly as read.
    """

    source: str
    rows: pd.DataFrame
    valid: pd.DataFrame
    features: list[str]
    files: list[str] = field(default_factory=list)
    unreadable_records: int = 0
    problems: dict[str, dict[str, int]] = field(default_factory=dict)
    invalid_reasons: pd.Series = field(default_factory=lambda: pd.Series(dtype=str))
    has_predictions: bool = False
    has_confidence: bool = False
    model_versions: dict[str, int] = field(default_factory=dict)
    first_timestamp: str | None = None
    last_timestamp: str | None = None
    raw: pd.DataFrame | None = None

    @property
    def total_rows(self) -> int:
        return len(self.rows)

    @property
    def invalid_rows(self) -> int:
        return int((self.invalid_reasons != "").sum())

    @property
    def invalid_share(self) -> float:
        return self.invalid_rows / self.total_rows if self.total_rows else 0.0

    @property
    def predictions(self) -> pd.DataFrame:
        """Valid rows that also have a valid prediction (the input of prediction monitoring)."""
        if not self.has_predictions:
            return self.valid.iloc[0:0]
        return self.valid[self.valid[PREDICTION].notna()]

    def invalid_examples(self) -> pd.DataFrame:
        """Up to MAX_INVALID_EXAMPLES invalid rows as read, with the reasons."""
        mask = self.invalid_reasons != ""
        source = self.raw if self.raw is not None else self.rows
        examples = source.loc[mask].head(MAX_INVALID_EXAMPLES).copy()
        examples.insert(0, "problems", self.invalid_reasons[mask].head(MAX_INVALID_EXAMPLES))
        return examples


def load_current_file(path: str | Path) -> PredictionLog:
    """Read a CSV, Parquet or JSON Lines (prediction log) file."""
    path = Path(path)
    if not path.is_file():
        raise MonitoringDataError(f"Current data file not found: {path}")
    try:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            return read_log_files([path])
        return PredictionLog(frame=load_dataset(path), files=[path])
    except (OSError, ValueError) as exc:
        raise MonitoringDataError(f"Could not read {path}: {exc}") from exc


def _is_bool(series: pd.Series) -> pd.Series:
    return series.map(lambda value: isinstance(value, bool | np.bool_))


def _check_numbers(series: pd.Series, *, low: float | None, high: float | None) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Numeric values (NaN where unusable) and a mask per problem."""
    is_bool = _is_bool(series)
    numeric = pd.to_numeric(series.where(~is_bool), errors="coerce").astype(float)
    finite = np.isfinite(numeric)
    blank = series.map(lambda value: isinstance(value, str) and not value.strip())
    masks = {
        "missing": series.isna() | blank,
        "non_numeric": series.notna() & ~blank & numeric.isna(),  # text, booleans, objects
        "non_finite": numeric.notna() & ~finite,
    }
    if low is not None:
        masks["below_min"] = finite & (numeric < low)
    if high is not None:
        masks["above_max"] = finite & (numeric > high)
    return numeric.where(finite), masks


def check_current_data(
    frame: pd.DataFrame,
    *,
    schema: DatasetSchema,
    features: Sequence[str],
    classes: Sequence[int],
    source: str,
    files: Sequence[str | Path] = (),
    unreadable_records: int = 0,
) -> CurrentData:
    """Check every row; never raises for bad values, only when feature columns are missing entirely."""
    features = list(features)
    frame = frame.reset_index(drop=True)
    if frame.empty:
        empty = pd.DataFrame(columns=features)
        return CurrentData(source=source, rows=empty, valid=empty, features=features,
                           files=[str(f) for f in files], unreadable_records=unreadable_records)

    missing_columns = [name for name in features if name not in frame.columns]
    if missing_columns:
        raise MonitoringDataError(f"{source} has no column(s) {missing_columns}; expected the model's features")

    rows = pd.DataFrame(index=frame.index)
    problems: dict[str, dict[str, int]] = {}
    reasons = [[] for _ in range(len(frame))]
    feature_invalid = pd.Series(False, index=frame.index)

    def record(column: str, masks: dict[str, pd.Series]) -> pd.Series:
        any_problem = pd.Series(False, index=frame.index)
        for kind, mask in masks.items():
            mask = mask.fillna(False).astype(bool)
            if mask.any():
                problems.setdefault(column, {})[kind] = int(mask.sum())
                for position in np.flatnonzero(mask.to_numpy()):
                    reasons[position].append(f"{column}: {kind}")
                any_problem |= mask
        return any_problem

    for name in features:
        rule = schema.columns.get(name)
        # Out-of-range values stay in ``rows`` (the quality report shows them); unusable ones become NaN.
        numeric, masks = _check_numbers(frame[name], low=rule.min if rule else None, high=rule.max if rule else None)
        rows[name] = numeric
        feature_invalid |= record(name, masks)

    has_predictions = PREDICTION in frame.columns
    if has_predictions:
        raw = frame[PREDICTION]
        numeric = pd.to_numeric(raw.where(~_is_bool(raw)), errors="coerce")
        allowed = numeric.isin(list(classes))
        masks = {"missing": raw.isna(), "not_a_class": raw.notna() & ~allowed}
        record(PREDICTION, masks)
        rows[PREDICTION] = numeric.where(allowed).astype("Int64")

    has_confidence = CONFIDENCE in frame.columns and frame[CONFIDENCE].notna().any()
    if has_confidence:
        numeric, masks = _check_numbers(frame[CONFIDENCE], low=0.0, high=1.0)
        masks.pop("missing")  # a prediction without probabilities is fine
        bad = record(CONFIDENCE, masks)
        rows[CONFIDENCE] = numeric.where(~bad)

    first = last = None
    if "timestamp" in frame.columns:
        stamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True, format="ISO8601")
        record("timestamp", {"unreadable": frame["timestamp"].notna() & stamps.isna()})
        if stamps.notna().any():
            first, last = stamps.min().isoformat(), stamps.max().isoformat()

    for column in ("model_version", "timestamp", "request_id"):
        if column in frame.columns:
            rows[column] = frame[column]
    versions = frame["model_version"].dropna().astype(str).value_counts() if "model_version" in frame.columns else {}

    invalid_reasons = pd.Series(["; ".join(r) for r in reasons], index=frame.index)
    return CurrentData(
        source=source,
        rows=rows,
        valid=rows[~feature_invalid].reset_index(drop=True),
        features=features,
        files=[str(f) for f in files],
        unreadable_records=unreadable_records,
        problems=problems,
        invalid_reasons=invalid_reasons,
        has_predictions=has_predictions,
        has_confidence=has_confidence,
        model_versions={str(k): int(v) for k, v in dict(versions).items()},
        first_timestamp=first,
        last_timestamp=last,
        raw=frame[[c for c in [*METADATA_COLUMNS, *features, PREDICTION, CONFIDENCE] if c in frame.columns]],
    )


def summarize_problems(current: CurrentData) -> dict[str, Any]:
    return {
        "rows_read": current.total_rows,
        "unreadable_records": current.unreadable_records,
        "invalid_rows": current.invalid_rows,
        "invalid_share": round(current.invalid_share, 4),
        "valid_feature_rows": len(current.valid),
        "rows_with_valid_prediction": len(current.predictions),
        "problems_by_column": current.problems,
    }
