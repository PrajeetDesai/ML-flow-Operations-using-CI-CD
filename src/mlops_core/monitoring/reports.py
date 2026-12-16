"""Evidently reports for monitoring, and the numbers the monitoring summary takes from them.

* Feature drift: ``DataDriftPreset`` over the model's features, current vs. reference. Evidently picks
  the test per column (K-S for numeric columns of up to 1000 rows, Wasserstein distance above).
* Data quality: ``DataSummaryPreset`` (statistics side by side with the reference) plus explicit
  tests derived from the data contract: per column, the share of missing/unusable values and of
  values outside the physical bounds must not exceed ``max_invalid_share``, and there must be at
  least ``min_rows`` rows. (Evidently's automatic tests, "within 10 % of the reference" for every
  statistic, fail even for fresh samples of the training distribution, so they are not used.)
* Prediction drift: the predicted class mix (chi-square) and the model's confidence, i.e. the
  probability of the predicted class (K-S), current vs. the model's predictions on the reference.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.metrics import (
    DuplicatedRowCount,
    MeanValue,
    MinValue,
    MissingValueCount,
    OutRangeValueCount,
    QuantileValue,
    RowCount,
    UniqueValueCount,
    ValueDrift,
)
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.tests import gte, lte

from mlops_core.data.schema import DatasetSchema
from mlops_core.monitoring.current_data import CONFIDENCE, PREDICTION
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)


def _dataset(frame: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str] = ()) -> Dataset:
    columns = [*numerical, *categorical]
    data = frame[columns].copy()
    for name in categorical:
        data[name] = data[name].astype(int)
    definition = DataDefinition(numerical_columns=list(numerical), categorical_columns=list(categorical))
    return Dataset.from_pandas(data, data_definition=definition)


def _status(test: dict[str, Any]) -> str:
    status = test.get("status")
    return str(getattr(status, "value", status))


def test_results(snapshot: Snapshot) -> list[dict[str, str]]:
    """Every Evidently test in the snapshot: name, status (SUCCESS, FAIL, ...) and description."""
    return [
        {"name": test["name"], "status": _status(test), "description": test.get("description", "")}
        for test in snapshot.dict().get("tests", [])
    ]


def save_html(snapshot: Snapshot, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return path


# ---------------------------------------------------------------- feature drift


def feature_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: Sequence[str], *, drift_share: float
) -> Snapshot:
    preset = DataDriftPreset(columns=list(features), drift_share=drift_share)
    return Report([preset], include_tests=True).run(
        current_data=_dataset(current, features), reference_data=_dataset(reference, features)
    )


def _value_drift(snapshot: Snapshot) -> dict[str, dict[str, Any]]:
    """Column -> method, threshold, score and drift decision of every ValueDrift metric."""
    data = snapshot.dict()
    results: dict[str, dict[str, Any]] = {}
    for metric in data["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":ValueDrift"):
            method, threshold, score = config.get("method", ""), config.get("threshold"), float(metric["value"])
            # Fallback rule if no test is attached: p-values drift below the threshold, distances above it.
            drifted = score < threshold if "p_value" in method else score >= threshold
            results[config["column"]] = {
                "method": method, "threshold": threshold, "score": round(score, 6), "drift_detected": bool(drifted)
            }
    for test in data.get("tests", []):
        params = test.get("metric_config", {}).get("params", {})
        if params.get("type", "").endswith(":ValueDrift") and params.get("column") in results:
            results[params["column"]]["drift_detected"] = _status(test) == "FAIL"
    return results


def summarize_feature_drift(snapshot: Snapshot, *, drift_share: float) -> dict[str, Any]:
    columns = _value_drift(snapshot)
    drifted = sorted(name for name, result in columns.items() if result["drift_detected"])
    share = len(drifted) / len(columns) if columns else 0.0
    for metric in snapshot.dict()["metrics"]:
        if metric["config"]["type"].endswith(":DriftedColumnsCount"):
            share = float(metric["value"]["share"])
    return {
        "dataset_drift": share >= drift_share,
        "drifted_columns": drifted,
        "drifted_share": round(share, 4),
        "drift_share_threshold": drift_share,
        "columns": columns,
    }


# ---------------------------------------------------------------- data quality


def data_quality_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Sequence[str],
    schema: DatasetSchema,
    *,
    min_rows: int,
    max_invalid_share: float,
) -> Snapshot:
    # The preset's own tests are switched off at report level (``include_tests=False``): Evidently
    # 0.7.23 fails to render ``DataSummaryPreset(include_tests=False)``. Explicit tests still run.
    metrics: list[Any] = [
        DataSummaryPreset(columns=list(features)),
        RowCount(tests=[gte(min_rows)]),
        DuplicatedRowCount(tests=[]),
    ]
    for name in features:
        metrics.append(MissingValueCount(column=name, tests=[], share_tests=[lte(max_invalid_share)]))
        rule = schema.columns.get(name)
        if rule is not None and (rule.min is not None or rule.max is not None):
            low = rule.min if rule.min is not None else -sys.float_info.max
            high = rule.max if rule.max is not None else sys.float_info.max
            metrics.append(
                OutRangeValueCount(column=name, left=low, right=high, tests=[], share_tests=[lte(max_invalid_share)])
            )
    return Report(metrics, include_tests=False).run(
        current_data=_dataset(current, features), reference_data=_dataset(reference, features)
    )


def summarize_data_quality(snapshot: Snapshot) -> dict[str, Any]:
    tests = test_results(snapshot)
    failed = [test for test in tests if test["status"] == "FAIL"]
    duplicates = 0
    for metric in snapshot.dict()["metrics"]:
        if metric["config"]["type"].endswith(":DuplicatedRowCount"):
            duplicates = int(metric["value"]["count"]) if isinstance(metric["value"], dict) else int(metric["value"])
    return {
        "tests_run": len(tests),
        "tests_failed": len(failed),
        "failed_tests": [f"{test['name']}: {test['description']}" for test in failed],
        "duplicated_rows": duplicates,
    }


# ---------------------------------------------------------------- predictions


def prediction_drift_report(reference: pd.DataFrame, current: pd.DataFrame, *, confidence: bool) -> Snapshot:
    numerical = [CONFIDENCE] if confidence else []
    # ``tests=[]`` on the statistics: with ``include_tests=True`` Evidently would otherwise add
    # "within 10 % of the reference" tests to them. ValueDrift keeps its drift test.
    metrics: list[Any] = [
        UniqueValueCount(column=PREDICTION, tests=[]),
        ValueDrift(column=PREDICTION),
    ]
    if confidence:
        metrics += [
            ValueDrift(column=CONFIDENCE),
            MeanValue(column=CONFIDENCE, tests=[]),
            MinValue(column=CONFIDENCE, tests=[]),
            QuantileValue(column=CONFIDENCE, quantile=0.25, tests=[]),
            QuantileValue(column=CONFIDENCE, quantile=0.5, tests=[]),
        ]
    return Report(metrics, include_tests=True).run(
        current_data=_dataset(current, numerical, [PREDICTION]),
        reference_data=_dataset(reference, numerical, [PREDICTION]),
    )


def _class_shares(predictions: pd.Series, classes: Sequence[int]) -> dict[str, float]:
    counts = predictions.astype(int).value_counts()
    total = int(counts.sum())
    return {str(label): round(int(counts.get(label, 0)) / total, 4) if total else 0.0 for label in classes}


def summarize_prediction_drift(
    snapshot: Snapshot, reference: pd.DataFrame, current: pd.DataFrame, classes: Sequence[int]
) -> dict[str, Any]:
    drift = _value_drift(snapshot)
    summary: dict[str, Any] = {
        "prediction_drift": any(result["drift_detected"] for result in drift.values()),
        "class_drift": drift.get(PREDICTION),
        "class_share": {
            "reference": _class_shares(reference[PREDICTION], classes),
            "current": _class_shares(current[PREDICTION], classes),
        },
    }
    if CONFIDENCE in drift:
        summary["confidence_drift"] = drift[CONFIDENCE]
        summary["confidence"] = {
            name: {
                "mean": round(float(frame[CONFIDENCE].mean()), 4),
                "median": round(float(frame[CONFIDENCE].median()), 4),
                "share_below_0.8": round(float((frame[CONFIDENCE] < 0.8).mean()), 4),
            }
            for name, frame in (("reference", reference), ("current", current))
        }
    return summary
