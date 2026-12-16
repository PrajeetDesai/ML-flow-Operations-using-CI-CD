"""Data validation.

* ``validate_dataframe``: quick structural guard used inside other components (raises on failure).
* ``validate_against_schema``: full data-quality checks against a ``DatasetSchema``; returns a
  ``ValidationReport`` describing every check (missing values, duplicates, data types, invalid values).
* ``load_validated_dataset``: load a file only if its validation report passed and matches the file.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from mlops_core.data.io import file_sha256, load_dataset
from mlops_core.data.schema import ColumnSchema, DatasetSchema

CheckStatus = Literal["passed", "warning", "failed"]
MAX_EXAMPLE_ROWS = 5


class DataValidationError(ValueError):
    """Raised when data does not meet expectations. ``report`` holds the full results, if available."""

    def __init__(self, message: str, report: ValidationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


def validate_dataframe(
    frame: pd.DataFrame,
    required_columns: Iterable[str] = (),
    *,
    allow_empty: bool = False,
) -> None:
    """Raise ``DataValidationError`` if the frame is empty or misses required columns."""
    if not allow_empty and frame.empty:
        raise DataValidationError("DataFrame is empty")

    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")


# --------------------------------------------------------------------------------------
# Schema-based validation
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationReport:
    dataset: str
    n_rows: int
    n_columns: int
    checks: list[CheckResult]

    @property
    def passed(self) -> bool:
        """True when no check failed (warnings are allowed)."""
        return not self.failed_checks

    @property
    def status(self) -> CheckStatus:
        if self.failed_checks:
            return "failed"
        if any(check.status == "warning" for check in self.checks):
            return "warning"
        return "passed"

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [check for check in self.checks if check.status == "failed"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "status": self.status,
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "checks": [asdict(check) for check in self.checks],
        }


def _schema_columns_present(frame: pd.DataFrame, schema: DatasetSchema) -> list[str]:
    return [name for name in schema.columns if name in frame.columns]


def check_row_count(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    rows = len(frame)
    if rows < schema.min_rows:
        return CheckResult(
            "row_count", "failed", f"{rows} rows; at least {schema.min_rows} required",
            {"rows": rows, "min_rows": schema.min_rows},
        )
    return CheckResult(
        "row_count", "passed", f"{rows} rows (minimum {schema.min_rows})",
        {"rows": rows, "min_rows": schema.min_rows},
    )


def check_columns(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    expected = list(schema.columns)
    missing = [name for name in expected if name not in frame.columns]
    unexpected = [name for name in frame.columns if name not in schema.columns]
    details = {"missing": missing, "unexpected": unexpected}

    if missing:
        return CheckResult("columns", "failed", f"Missing expected columns: {missing}", details)
    if unexpected:
        return CheckResult("columns", "warning", f"Columns not in schema: {unexpected}", details)
    return CheckResult("columns", "passed", f"All {len(expected)} expected columns present", details)


def _dtype_matches(series: pd.Series, column: ColumnSchema) -> bool:
    if is_bool_dtype(series):
        return False
    if column.dtype == "integer":
        return is_integer_dtype(series)
    return is_numeric_dtype(series)


def check_data_types(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    mismatches = {
        name: {"expected": schema.columns[name].dtype, "actual": str(frame[name].dtype)}
        for name in _schema_columns_present(frame, schema)
        if not _dtype_matches(frame[name], schema.columns[name])
    }
    if mismatches:
        return CheckResult(
            "data_types", "failed", f"{len(mismatches)} column(s) have unexpected types",
            {"mismatches": mismatches},
        )
    return CheckResult("data_types", "passed", "All column types match the schema", {"mismatches": {}})


def check_missing_values(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    counts = frame[_schema_columns_present(frame, schema)].isna().sum()
    missing = {name: int(count) for name, count in counts.items() if count}
    violations = {name: count for name, count in missing.items() if not schema.columns[name].nullable}
    details = {"total_missing": int(counts.sum()), "missing_by_column": missing}

    if violations:
        return CheckResult(
            "missing_values", "failed",
            f"{sum(violations.values())} missing value(s) in non-nullable column(s): {sorted(violations)}",
            details,
        )
    if missing:
        return CheckResult(
            "missing_values", "passed", "Missing values only in nullable columns", details
        )
    return CheckResult("missing_values", "passed", "No missing values", details)


def check_duplicates(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    duplicated = frame.duplicated(keep="first")
    count = int(duplicated.sum())
    details = {
        "duplicate_rows": count,
        "example_rows": frame.index[duplicated.to_numpy()][:MAX_EXAMPLE_ROWS].tolist(),
    }
    if count == 0:
        return CheckResult("duplicates", "passed", "No duplicate rows", details)
    if schema.allow_duplicates:
        return CheckResult("duplicates", "warning", f"{count} duplicate row(s) (allowed by schema)", details)
    return CheckResult("duplicates", "failed", f"{count} duplicate row(s)", details)


def _invalid_value_masks(series: pd.Series, column: ColumnSchema) -> dict[str, pd.Series]:
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    finite = np.isfinite(numeric)
    masks = {
        "non_numeric": series.notna() & numeric.isna(),
        "non_finite": numeric.notna() & ~finite,
    }
    if column.min is not None:
        masks["below_min"] = finite & (numeric < column.min)
    if column.max is not None:
        masks["above_max"] = finite & (numeric > column.max)
    if column.allowed_values is not None:
        masks["not_allowed"] = finite & ~numeric.isin(column.allowed_values)
    return masks


def check_invalid_values(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    issues: dict[str, dict[str, Any]] = {}
    for name in _schema_columns_present(frame, schema):
        masks = _invalid_value_masks(frame[name], schema.columns[name])
        counts = {kind: int(mask.sum()) for kind, mask in masks.items() if mask.any()}
        if counts:
            any_invalid = pd.concat(masks.values(), axis=1).any(axis=1)
            examples = frame.index[any_invalid.to_numpy()][:MAX_EXAMPLE_ROWS].tolist()
            issues[name] = {**counts, "example_rows": examples}

    if issues:
        total = sum(count for issue in issues.values() for kind, count in issue.items() if kind != "example_rows")
        return CheckResult(
            "invalid_values", "failed", f"{total} invalid value(s) in {len(issues)} column(s)",
            {"issues": issues},
        )
    return CheckResult(
        "invalid_values", "passed", "All values are numeric, finite and within schema rules",
        {"issues": {}},
    )


def load_validated_dataset(data_path: str | Path, report_path: str | Path) -> pd.DataFrame:
    """Load a dataset only if its validation report passed and still matches the file.

    The report's SHA-256 must equal the file's current checksum, so data edited after
    validation is rejected instead of being processed silently.

    Raises:
        FileNotFoundError: The data file does not exist.
        DataValidationError: The report is missing, unreadable, not passed, or for different data.
    """
    data_path, report_path = Path(data_path), Path(report_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not report_path.is_file():
        raise DataValidationError(f"No validation report for {data_path}: expected {report_path}")

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Could not read validation report {report_path}: {exc}") from exc

    if report.get("passed") is not True:
        raise DataValidationError(
            f"{data_path.name} did not pass validation (status: {report.get('status', 'unknown')}); "
            f"see {report_path}"
        )
    validated_sha256 = report.get("metadata", {}).get("sha256")
    if validated_sha256 != file_sha256(data_path):
        raise DataValidationError(
            f"{data_path.name} has changed since it was validated (checksum mismatch); "
            "run the ingestion stage again"
        )
    return load_dataset(data_path)


CHECKS = (
    check_row_count,
    check_columns,
    check_data_types,
    check_missing_values,
    check_duplicates,
    check_invalid_values,
)


def validate_against_schema(frame: pd.DataFrame, schema: DatasetSchema) -> ValidationReport:
    """Run every data-quality check and collect the results (never raises for bad data)."""
    return ValidationReport(
        dataset=schema.dataset,
        n_rows=len(frame),
        n_columns=frame.shape[1],
        checks=[check(frame, schema) for check in CHECKS],
    )
