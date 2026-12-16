"""Data ingestion stage: fetch dataset -> save raw CSV -> validate against schema -> write report.

Run from the project root:
    python scripts/run_ingestion.py [--config configs/config.yaml]

Exit codes: 0 = success, 1 = data validation failed (report still written),
2 = configuration, schema or ingestion error.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass

from mlops_core.config import AppConfig
from mlops_core.data.ingestion import DataIngestionError, IngestionResult, ingest_dataset
from mlops_core.data.io import load_dataset
from mlops_core.data.report import ReportPaths, build_report, write_validation_report
from mlops_core.data.schema import SchemaError, load_schema
from mlops_core.data.validation import DataValidationError, ValidationReport, validate_against_schema
from mlops_core.pipelines.common import load_stage_config, parse_stage_args
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path as _display_path

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_VALIDATION_FAILED = 1
EXIT_ERROR = 2

_LOG_LEVEL_BY_STATUS = {"passed": logging.INFO, "warning": logging.WARNING, "failed": logging.ERROR}


@dataclass(frozen=True)
class DataIngestionOutput:
    ingestion: IngestionResult
    validation: ValidationReport
    reports: ReportPaths


def run_data_ingestion(config: AppConfig) -> DataIngestionOutput:
    """Run the ingestion stage.

    Raises:
        SchemaError: The schema is missing, malformed or for a different dataset.
        DataIngestionError: The dataset cannot be fetched, written or read back.
        DataValidationError: The data failed validation (the report is written first).
    """
    started = time.perf_counter()
    dataset = config.data.dataset_name
    logger.info("Data ingestion started: dataset=%s, output=%s", dataset, _display_path(config.raw_data_path))

    # Load the schema first: a broken data contract should stop the run before any data is written.
    if config.data.schema_file is None:
        raise SchemaError("No schema configured (set data.schema_file in the config)")
    schema = load_schema(config.data.schema_file)
    if schema.dataset != dataset:
        raise SchemaError(f"Schema describes dataset '{schema.dataset}', but the config asks for '{dataset}'")
    logger.info("Loaded schema %s (%d columns)", _display_path(config.data.schema_file), len(schema.columns))

    ingestion = ingest_dataset(dataset, config.raw_data_path)

    # Validate the file as stored, so problems introduced by the CSV round trip are caught too.
    try:
        frame = load_dataset(ingestion.path)
    except (OSError, ValueError) as exc:
        raise DataIngestionError(f"Could not read back {ingestion.path}: {exc}") from exc

    validation = validate_against_schema(frame, schema)
    for check in validation.checks:
        logger.log(
            _LOG_LEVEL_BY_STATUS[check.status],
            "Check %-15s %-7s %s", check.name, check.status.upper(), check.message,
        )

    report = build_report(
        validation,
        frame,
        target=schema.target,
        metadata={
            "source": ingestion.source,
            "raw_file": _display_path(ingestion.path),
            "size_bytes": ingestion.size_bytes,
            "sha256": ingestion.sha256,
            "schema_file": _display_path(config.data.schema_file),
        },
    )
    report_path = config.validation_report_path
    reports = write_validation_report(report, report_path.parent, report_path.stem)
    logger.info("Validation report written: %s, %s", _display_path(reports.json), _display_path(reports.markdown))

    elapsed = time.perf_counter() - started
    if not validation.passed:
        failed = ", ".join(check.name for check in validation.failed_checks)
        raise DataValidationError(
            f"Validation failed for '{dataset}' (failed checks: {failed}); see {_display_path(reports.markdown)}",
            report=validation,
        )

    logger.info(
        "Data ingestion finished in %.2fs: %d rows x %d columns, validation %s",
        elapsed, ingestion.n_rows, ingestion.n_columns, validation.status.upper(),
    )
    return DataIngestionOutput(ingestion=ingestion, validation=validation, reports=reports)


def main(argv: list[str] | None = None) -> int:
    args = parse_stage_args("Ingest the configured dataset into data/raw and validate it.", argv)
    config = load_stage_config(args.config, "ingestion.log")
    if config is None:
        return EXIT_ERROR

    try:
        run_data_ingestion(config)
    except DataValidationError as exc:
        logger.error("%s", exc)
        return EXIT_VALIDATION_FAILED
    except (SchemaError, DataIngestionError) as exc:
        logger.error("Data ingestion failed: %s", exc)
        return EXIT_ERROR
    except Exception:
        logger.exception("Unexpected error during data ingestion")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
