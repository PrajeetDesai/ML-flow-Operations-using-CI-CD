"""Monitoring stage: compare incoming data and predictions with the training data (Evidently).

Run from the project root:
    python scripts/run_monitoring.py                      # the API's prediction log, last 7 days
    python scripts/run_monitoring.py --days 1
    python scripts/run_monitoring.py --current batch.csv  # a file: CSV, Parquet or JSON Lines

Reference: the training split of the validated raw data (the rows recorded in
``preprocessing_config.json``), with the predictions of the pipeline's model on it.
Current: the API's prediction log (``paths.prediction_log_dir``) or a file. A file without a
``prediction`` column is scored with the pipeline's model.

Every run writes a folder ``artifacts/reports/monitoring/<UTC time>/`` with:
    data_quality.html      statistics vs. the reference, data-contract tests (missing, out of range, row count)
    data_drift.html        feature drift, one statistical test per feature
    prediction_drift.html  predicted class mix and model confidence vs. the reference
    summary.json / .md     status, alerts and the key numbers
    invalid_rows.csv       rows that break the data contract, with the reasons (only if there are any)
and updates ``latest.json`` (the last summary) and ``history.jsonl`` (one line per run) next to it.

Status and exit code:
    ok                 0  no alert
    alert              1  data drift, prediction drift, or data quality below the contract
    insufficient_data  2  fewer than ``monitoring.min_rows`` valid rows: drift not judged
    no_data            2  nothing to monitor (empty log or file)
    error              2  configuration, reference data/model or current data unusable
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_core.config import AppConfig
from mlops_core.data.io import CSV_WRITE_OPTIONS, file_sha256
from mlops_core.data.schema import DatasetSchema, SchemaError, load_schema
from mlops_core.data.validation import DataValidationError, load_validated_dataset
from mlops_core.models.persistence import load_model
from mlops_core.monitoring.current_data import (
    CONFIDENCE,
    PREDICTION,
    CurrentData,
    MonitoringDataError,
    check_current_data,
    load_current_file,
    summarize_problems,
)
from mlops_core.monitoring.prediction_log import read_prediction_log
from mlops_core.pipelines.common import load_stage_config, parse_stage_args
from mlops_core.pipelines.preprocessing import processed_paths
from mlops_core.pipelines.training import training_paths
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_ALERT = 1
EXIT_ERROR = 2

OK, ALERT, INSUFFICIENT_DATA, NO_DATA, ERROR = "ok", "alert", "insufficient_data", "no_data", "error"
EXIT_CODES = {OK: EXIT_OK, ALERT: EXIT_ALERT, INSUFFICIENT_DATA: EXIT_ERROR, NO_DATA: EXIT_ERROR, ERROR: EXIT_ERROR}

DATA_DRIFT, PREDICTION_DRIFT, DATA_QUALITY = "data_drift", "prediction_drift", "data_quality"

QUALITY_REPORT = "data_quality.html"
DRIFT_REPORT = "data_drift.html"
PREDICTION_REPORT = "prediction_drift.html"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
INVALID_ROWS = "invalid_rows.csv"
LATEST = "latest.json"
HISTORY = "history.jsonl"
RUN_DIR_PATTERN = re.compile(r"^\d{8}T\d{6}Z(-\d+)?$")


class ReferenceDataError(RuntimeError):
    """The reference (training data and model) cannot be built: run the pipeline (dvc repro) first."""


def monitoring_dir(config: AppConfig) -> Path:
    return config.paths.reports_dir / "monitoring"


# ---------------------------------------------------------------- reference


@dataclass
class Reference:
    frame: pd.DataFrame  # features + prediction + confidence
    features: list[str]
    classes: list[int]
    model: Any
    model_version: str | None  # registered version of the pipeline's model, if it was registered
    source: str


def _predict(model: Any, frame: pd.DataFrame, features: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(frame[list(features)])
    labels = np.asarray(model.classes_)[probabilities.argmax(axis=1)].astype(int)
    return labels, probabilities.max(axis=1)


def build_reference(config: AppConfig) -> Reference:
    """Training rows of the validated raw data and the pipeline model's predictions on them."""
    metadata_path = processed_paths(config).metadata
    model_path = training_paths(config).model
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        features = list(metadata["feature_columns"])
        train_rows = list(metadata["split"]["train_source_rows"])
        recorded_sha256 = metadata["input"]["sha256"]
    except FileNotFoundError as exc:
        raise ReferenceDataError(f"Preprocessing metadata not found: {display_path(metadata_path)}") from exc
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ReferenceDataError(f"Could not read preprocessing metadata {display_path(metadata_path)}: {exc}") from exc

    try:
        raw = load_validated_dataset(config.raw_data_path, config.validation_report_path)
    except (FileNotFoundError, DataValidationError) as exc:
        raise ReferenceDataError(f"Reference data unusable: {exc}") from exc
    if file_sha256(config.raw_data_path) != recorded_sha256:
        raise ReferenceDataError(
            f"{config.raw_data_path.name} changed since preprocessing; run the pipeline again (dvc repro)"
        )
    if not train_rows or max(train_rows) >= len(raw) or min(train_rows) < 0:
        raise ReferenceDataError("The recorded training rows do not match the raw data; run the pipeline again")

    if not model_path.is_file():
        raise ReferenceDataError(f"Model not found: {display_path(model_path)}; run the training stage first")
    try:
        model = load_model(model_path)
        model_features = list(model.feature_names_in_)
    except Exception as exc:  # noqa: BLE001 - any load failure means no usable reference model
        raise ReferenceDataError(f"Could not load the model {display_path(model_path)}: {exc}") from exc
    if model_features != features:
        raise ReferenceDataError(f"The model's features {model_features} differ from the preprocessing features")

    frame = raw.iloc[train_rows][features].reset_index(drop=True)
    frame[PREDICTION], frame[CONFIDENCE] = _predict(model, frame, features)

    version = None
    run_record = training_paths(config).mlflow_run
    if run_record.is_file():
        try:
            version = json.loads(run_record.read_text(encoding="utf-8")).get("registered_model_version")
        except (OSError, json.JSONDecodeError):
            version = None
    return Reference(
        frame=frame,
        features=features,
        classes=[int(label) for label in model.classes_],
        model=model,
        model_version=str(version) if version is not None else None,
        source=f"{display_path(config.raw_data_path)} (training split, {len(frame)} rows)",
    )


# ---------------------------------------------------------------- current data


def load_current(
    config: AppConfig,
    reference: Reference,
    schema: DatasetSchema,
    *,
    current_path: Path | None = None,
    days: int | None = None,
    now: datetime | None = None,
) -> CurrentData:
    if current_path is not None:
        log = load_current_file(current_path)
        source = display_path(current_path)
    else:
        directory = config.paths.prediction_log_dir
        try:
            log = read_prediction_log(directory, days=days, now=now)
        except OSError as exc:
            raise MonitoringDataError(f"Could not read the prediction log in {display_path(directory)}: {exc}") from exc
        window = f"last {days} day(s)" if days else "all days"
        source = f"prediction log {display_path(directory)} ({window})"
    return check_current_data(
        log.frame,
        schema=schema,
        features=reference.features,
        classes=reference.classes,
        source=source,
        files=[display_path(path) for path in log.files],
        unreadable_records=log.unreadable_records,
    )


def _score_missing_predictions(current: CurrentData, reference: Reference) -> str:
    """Where the current predictions come from; scores the valid rows if the input has none."""
    if current.has_predictions:
        return "input"
    if not current.valid.empty:
        labels, confidence = _predict(reference.model, current.valid, reference.features)
        current.valid[PREDICTION] = pd.array(labels, dtype="Int64")
        current.valid[CONFIDENCE] = confidence
        current.has_predictions = current.has_confidence = True
    return "computed with the reference model (the input has no prediction column)"


# ---------------------------------------------------------------- run


@dataclass
class MonitoringResult:
    status: str
    alerts: list[str]
    run_dir: Path
    summary: dict[str, Any]
    reports: dict[str, Path] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


def _run_dir(base: Path, now: datetime) -> Path:
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path, counter = base / stamp, 1
    while path.exists():
        counter += 1
        path = base / f"{stamp}-{counter}"
    path.mkdir(parents=True)
    return path


def prune_runs(base: Path, keep: int) -> list[Path]:
    """Delete all but the newest ``keep`` run folders (only folders named like a run id)."""
    runs = sorted(
        (path for path in base.iterdir() if path.is_dir() and RUN_DIR_PATTERN.match(path.name)),
        key=lambda path: (path.name[:16], int(path.name[17:] or 1)),
    )
    removed = runs[:-keep] if len(runs) > keep else []
    for path in removed:
        shutil.rmtree(path, ignore_errors=True)
    return removed


def _settings(config: AppConfig, days: int | None) -> dict[str, Any]:
    monitoring = config.monitoring
    return {
        "drift_share_threshold": monitoring.drift_share_threshold,
        "min_rows": monitoring.min_rows,
        "max_invalid_share": monitoring.max_invalid_share,
        "window_days": days,
    }


def run_monitoring(
    config: AppConfig,
    *,
    current_path: Path | None = None,
    days: int | None = None,
    now: datetime | None = None,
) -> MonitoringResult:
    """Build the reports for the current data and write them with a summary.

    ``days`` limits the prediction log to the last N days (ignored with ``current_path``); None
    means ``monitoring.window_days``. Problems with the data are reported, not raised; only a
    configuration or reference problem, or an unreadable/unusable current file, raises
    (``ReferenceDataError``, ``MonitoringDataError``, ``SchemaError``).
    """
    from mlops_core.monitoring import reports  # Evidently is slow to import

    started = time.perf_counter()
    now = now or datetime.now(timezone.utc)
    settings = config.monitoring
    days = None if current_path is not None else (days or settings.window_days)

    if config.data.schema_file is None:
        raise SchemaError("data.schema_file is not set; monitoring checks the data against the schema")
    schema = load_schema(config.data.schema_file)
    reference = build_reference(config)
    current = load_current(config, reference, schema, current_path=current_path, days=days, now=now)
    prediction_source = _score_missing_predictions(current, reference)

    run_dir = _run_dir(monitoring_dir(config), now)
    files: dict[str, Path] = {}
    alerts: list[str] = []
    messages: list[str] = []
    summary: dict[str, Any] = {
        "run_id": run_dir.name,
        "created_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "settings": _settings(config, days),
        "reference": {
            "source": reference.source,
            "rows": len(reference.frame),
            "model": display_path(training_paths(config).model),
            "model_version": reference.model_version,
        },
        "current": {
            "source": current.source,
            "files": current.files,
            "first_timestamp": current.first_timestamp,
            "last_timestamp": current.last_timestamp,
            "model_versions": current.model_versions,
            "prediction_source": prediction_source,
        },
    }

    total_records = current.total_rows + current.unreadable_records
    if current.total_rows == 0:
        status = NO_DATA
        if current.unreadable_records:
            alerts.append(DATA_QUALITY)
            messages.append(f"All {current.unreadable_records} record(s) are unreadable")
        else:
            messages.append(f"No data to monitor in {current.source}")
        summary["data_quality"] = summarize_problems(current)
    else:
        features = reference.features
        # Data quality: all rows read (unusable values are NaN, out-of-range values kept)
        quality = reports.data_quality_report(
            reference.frame, current.rows, features, schema,
            min_rows=settings.min_rows, max_invalid_share=settings.max_invalid_share,
        )
        files["data_quality"] = reports.save_html(quality, run_dir / QUALITY_REPORT)
        quality_summary = reports.summarize_data_quality(quality)
        problems = summarize_problems(current)
        bad_share = (current.invalid_rows + current.unreadable_records) / total_records
        problems["bad_record_share"] = round(bad_share, 4)
        summary["data_quality"] = {**problems, "evidently": quality_summary}
        contract_failures = [
            test for test in quality_summary["failed_tests"] if not test.startswith("Row count")
        ]
        if bad_share > settings.max_invalid_share or contract_failures:
            alerts.append(DATA_QUALITY)
            messages.append(
                f"{current.invalid_rows} invalid row(s) and {current.unreadable_records} unreadable record(s) "
                f"out of {total_records} ({bad_share:.1%}; limit {settings.max_invalid_share:.1%})"
            )
        if current.invalid_rows:
            files["invalid_rows"] = run_dir / INVALID_ROWS
            current.invalid_examples().to_csv(files["invalid_rows"], index=False, **CSV_WRITE_OPTIONS)

        # Feature drift: rows whose features all meet the contract
        valid = current.valid
        if len(valid) < settings.min_rows:
            status = INSUFFICIENT_DATA
            reason = f"{len(valid)} valid row(s), fewer than monitoring.min_rows = {settings.min_rows}"
            summary["data_drift"] = summary["prediction_drift"] = {"skipped": reason}
            messages.append(f"Drift not checked: {reason}")
        else:
            status = OK
            drift = reports.feature_drift_report(
                reference.frame, valid, features, drift_share=settings.drift_share_threshold
            )
            files["data_drift"] = reports.save_html(drift, run_dir / DRIFT_REPORT)
            summary["data_drift"] = reports.summarize_feature_drift(drift, drift_share=settings.drift_share_threshold)
            if summary["data_drift"]["dataset_drift"]:
                alerts.append(DATA_DRIFT)
                messages.append(
                    f"Data drift in {len(summary['data_drift']['drifted_columns'])} of {len(features)} features: "
                    + ", ".join(summary["data_drift"]["drifted_columns"])
                )
            elif summary["data_drift"]["drifted_columns"]:
                messages.append(
                    "Drift in " + ", ".join(summary["data_drift"]["drifted_columns"])
                    + " (below the dataset-drift threshold)"
                )

            # Prediction drift: valid rows with a valid prediction
            predicted = current.predictions
            if len(predicted) < settings.min_rows:
                reason = f"{len(predicted)} row(s) with a valid prediction, fewer than {settings.min_rows}"
                summary["prediction_drift"] = {"skipped": reason}
                messages.append(f"Prediction drift not checked: {reason}")
            else:
                # Confidence drift needs the probabilities (rows logged without them are left out)
                with_confidence = predicted[predicted[CONFIDENCE].notna()] if current.has_confidence else predicted[:0]
                confidence = len(with_confidence) >= settings.min_rows
                if confidence:
                    predicted = with_confidence
                elif current.has_confidence:
                    messages.append(f"Confidence drift not checked: fewer than {settings.min_rows} rows with probabilities")
                else:
                    messages.append("Confidence drift not checked: the input has no class probabilities")
                prediction = reports.prediction_drift_report(reference.frame, predicted, confidence=confidence)
                files["prediction_drift"] = reports.save_html(prediction, run_dir / PREDICTION_REPORT)
                summary["prediction_drift"] = reports.summarize_prediction_drift(
                    prediction, reference.frame, predicted, reference.classes
                )
                if summary["prediction_drift"]["prediction_drift"]:
                    alerts.append(PREDICTION_DRIFT)
                    messages.append(_prediction_message(summary["prediction_drift"]))
        if alerts:
            status = ALERT
    if status == NO_DATA and alerts:
        status = ALERT

    versions = set(current.model_versions)
    if reference.model_version and versions and versions != {reference.model_version}:
        messages.append(
            f"Current predictions come from model version(s) {sorted(versions)}; the reference predictions "
            f"from the pipeline's model (version {reference.model_version})"
        )

    summary.update(
        status=status,
        exit_code=EXIT_CODES[status],
        alerts=alerts,
        messages=messages,
        reports={name: path.name for name, path in files.items()},
        duration_seconds=round(time.perf_counter() - started, 2),
    )
    _write_summary(run_dir, summary)
    files["summary"] = run_dir / SUMMARY_JSON
    for path in prune_runs(run_dir.parent, settings.keep_runs):
        logger.info("Deleted old monitoring run %s (monitoring.keep_runs = %d)", path.name, settings.keep_runs)
    return MonitoringResult(status=status, alerts=alerts, run_dir=run_dir, summary=summary, reports=files)


def _prediction_message(result: dict[str, Any]) -> str:
    parts = []
    shares = result["class_share"]
    if result["class_drift"] and result["class_drift"]["drift_detected"]:
        parts.append(f"class mix {shares['current']} vs. reference {shares['reference']}")
    if result.get("confidence_drift", {}).get("drift_detected"):
        mean = result["confidence"]
        parts.append(f"mean confidence {mean['current']['mean']} vs. reference {mean['reference']['mean']}")
    return "Prediction drift: " + "; ".join(parts)


# ---------------------------------------------------------------- output


def record_error(config: AppConfig, message: str, *, now: datetime | None = None) -> Path:
    """Write a summary for a run that could not be carried out (status 'error')."""
    now = now or datetime.now(timezone.utc)
    run_dir = _run_dir(monitoring_dir(config), now)
    summary = {
        "run_id": run_dir.name,
        "created_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "status": ERROR,
        "exit_code": EXIT_ERROR,
        "alerts": [],
        "messages": [message],
        "reports": {},
    }
    _write_summary(run_dir, summary)
    return run_dir


def _write_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    text = json.dumps(summary, indent=2, default=str) + "\n"
    (run_dir / SUMMARY_JSON).write_text(text, encoding="utf-8", newline="\n")
    (run_dir / SUMMARY_MD).write_text(render_summary(summary), encoding="utf-8", newline="\n")
    base = run_dir.parent
    (base / LATEST).write_text(
        json.dumps({**summary, "run_dir": display_path(run_dir)}, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    drift = summary.get("data_drift", {})
    history = {
        "run_id": summary["run_id"],
        "created_at": summary["created_at"],
        "status": summary["status"],
        "alerts": summary["alerts"],
        "source": summary.get("current", {}).get("source"),
        "rows": summary.get("data_quality", {}).get("rows_read"),
        "invalid_rows": summary.get("data_quality", {}).get("invalid_rows"),
        "drifted_share": drift.get("drifted_share"),
        "prediction_drift": summary.get("prediction_drift", {}).get("prediction_drift"),
    }
    with (base / HISTORY).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(history, default=str) + "\n")


def render_summary(summary: dict[str, Any]) -> str:
    """The summary as Markdown, for people."""
    lines = [
        f"# Monitoring run {summary['run_id']}",
        "",
        f"- **Status:** {summary['status']} (exit code {summary['exit_code']})",
        f"- **Alerts:** {', '.join(summary['alerts']) or 'none'}",
        f"- **Created:** {summary['created_at']}",
    ]
    if "current" in summary:
        current, reference = summary["current"], summary["reference"]
        lines += [
            f"- **Current data:** {current['source']}"
            + (f", {current['first_timestamp']} to {current['last_timestamp']}" if current["first_timestamp"] else ""),
            f"- **Reference:** {reference['source']}; model {reference['model']}"
            + (f" (version {reference['model_version']})" if reference["model_version"] else ""),
        ]
    if summary["messages"]:
        lines += ["", "## Findings", "", *[f"- {message}" for message in summary["messages"]]]

    quality = summary.get("data_quality")
    if quality:
        lines += [
            "", "## Data quality", "",
            f"- Rows read: {quality['rows_read']}; unreadable records: {quality['unreadable_records']}",
            f"- Invalid rows: {quality['invalid_rows']} ({quality['invalid_share']:.1%}); "
            f"valid feature rows: {quality['valid_feature_rows']}",
        ]
        if quality["problems_by_column"]:
            lines += ["", "| Column | Problems |", "|---|---|"]
            lines += [
                f"| {column} | {', '.join(f'{kind}: {count}' for kind, count in kinds.items())} |"
                for column, kinds in quality["problems_by_column"].items()
            ]
        evidently = quality.get("evidently")
        if evidently:
            lines += ["", f"- Evidently tests: {evidently['tests_run'] - evidently['tests_failed']}/{evidently['tests_run']} passed"]
            lines += [f"  - FAIL {test}" for test in evidently["failed_tests"]]

    drift = summary.get("data_drift")
    if drift:
        lines += ["", "## Feature drift", ""]
        if "skipped" in drift:
            lines.append(f"Skipped: {drift['skipped']}")
        else:
            lines += [
                f"- Drifted features: {len(drift['drifted_columns'])}/{len(drift['columns'])} "
                f"(share {drift['drifted_share']:.2f}; dataset drift at {drift['drift_share_threshold']:.2f})",
                "", "| Feature | Test | Score | Threshold | Drift |", "|---|---|---|---|---|",
            ]
            lines += [
                f"| {name} | {r['method']} | {r['score']:.4f} | {r['threshold']} | {'yes' if r['drift_detected'] else 'no'} |"
                for name, r in drift["columns"].items()
            ]

    prediction = summary.get("prediction_drift")
    if prediction:
        lines += ["", "## Predictions", ""]
        if "skipped" in prediction:
            lines.append(f"Skipped: {prediction['skipped']}")
        else:
            shares = prediction["class_share"]
            lines += ["| Class | Reference share | Current share |", "|---|---|---|"]
            lines += [f"| {label} | {shares['reference'][label]:.1%} | {shares['current'][label]:.1%} |" for label in shares["reference"]]
            lines.append("")
            for name, key in (("Class mix", "class_drift"), ("Confidence", "confidence_drift")):
                result = prediction.get(key)
                if result:
                    lines.append(
                        f"- {name}: {result['method']} {result['score']:.4f} (threshold {result['threshold']}): "
                        + ("drift" if result["drift_detected"] else "no drift")
                    )
            if "confidence" in prediction:
                conf = prediction["confidence"]
                lines.append(
                    f"- Mean confidence: current {conf['current']['mean']}, reference {conf['reference']['mean']}"
                )

    if summary.get("reports"):
        lines += ["", "## Files", "", *[f"- {name}: `{file}`" for name, file in summary["reports"].items()]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI


def _add_arguments(parser) -> None:
    parser.add_argument("--current", type=Path, help="monitor this file (CSV, Parquet, JSON Lines) instead of the prediction log")
    parser.add_argument("--days", type=int, help="prediction log window in days (default: monitoring.window_days)")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_stage_args("Monitor data quality, data drift and prediction drift (Evidently).", argv, _add_arguments)
    if args.days is not None and args.days < 1:
        logger.error("--days must be at least 1")
        return EXIT_ERROR
    config = load_stage_config(args.config, "monitoring.log")
    if config is None:
        return EXIT_ERROR

    try:
        result = run_monitoring(config, current_path=args.current, days=args.days)
    except (ReferenceDataError, MonitoringDataError, SchemaError, OSError) as exc:
        logger.error("Monitoring failed: %s", exc)
        try:
            run_dir = record_error(config, str(exc))
            logger.info("Error summary: %s", display_path(run_dir / SUMMARY_JSON))
        except OSError as write_error:
            logger.error("Could not write the error summary: %s", write_error)
        return EXIT_ERROR
    except Exception:  # noqa: BLE001 - unexpected (e.g. inside Evidently): exit 2, not 1 (= alert)
        logger.exception("Monitoring failed unexpectedly")
        return EXIT_ERROR

    summary = result.summary
    for message in summary["messages"]:
        (logger.warning if result.alerts else logger.info)("%s", message)
    logger.info(
        "Monitoring %s%s in %.1fs: %s",
        result.status.upper(),
        f" ({', '.join(result.alerts)})" if result.alerts else "",
        summary["duration_seconds"],
        display_path(result.run_dir),
    )
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
