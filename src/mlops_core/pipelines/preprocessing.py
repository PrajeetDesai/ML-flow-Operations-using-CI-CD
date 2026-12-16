"""Preprocessing stage: validated raw data -> stratified train/test split -> fit on train -> save outputs.

Run from the project root:
    python scripts/run_preprocessing.py [--config configs/config.yaml]

Data-leakage safeguards:
    * Raw data is used only if its validation report passed and its checksum still matches.
    * The split happens before anything is fitted; train and test share no rows (checked).
    * The scikit-learn pipeline (imputer + StandardScaler) is fitted on the training rows only;
      the test rows are transformed with the training statistics.
    * The fitted pipeline is saved so training and inference reuse exactly the same transformation.

Reproducibility: the split uses a fixed random_state from the config, and outputs contain no
timestamps, so the same inputs and settings produce byte-identical CSV and metadata files.

Exit codes: 0 = success, 1 = input data not validated or leakage detected,
2 = configuration or processing error.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlops_core.config import AppConfig
from mlops_core.data.io import file_sha256, load_dataset, save_dataset
from mlops_core.data.validation import DataValidationError, load_validated_dataset
from mlops_core.models.persistence import load_model, save_model
from mlops_core.pipelines.common import library_versions, load_stage_config, parse_stage_args
from mlops_core.preprocessing import (
    DataLeakageError,
    PreprocessingError,
    SplitData,
    build_preprocessing_pipeline,
    check_no_leakage,
    class_distribution,
    describe_pipeline,
    fitted_numeric_parameters,
    infer_feature_types,
    split_features_target,
    stratified_split,
)
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_DATA_ERROR = 1
EXIT_ERROR = 2

TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
METADATA_FILE = "preprocessing_config.json"
PREPROCESSOR_FILE = "preprocessor.joblib"


@dataclass(frozen=True)
class ProcessedPaths:
    train: Path
    test: Path
    metadata: Path
    preprocessor: Path


def processed_paths(config: AppConfig) -> ProcessedPaths:
    """Where the preprocessing stage writes its outputs (also used by later stages to find them)."""
    processed = config.paths.processed_data_dir
    return ProcessedPaths(
        train=processed / TRAIN_FILE,
        test=processed / TEST_FILE,
        metadata=processed / METADATA_FILE,
        preprocessor=config.paths.models_dir / PREPROCESSOR_FILE,
    )


@dataclass(frozen=True)
class ProcessedData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    preprocessor: Pipeline
    metadata: dict[str, Any]


def load_processed_data(config: AppConfig) -> ProcessedData:
    """Load the preprocessing outputs after checking they are intact and leakage-free.

    Every file must match the checksum recorded in ``preprocessing_config.json``, the columns must
    be the recorded features + target, and the recorded train/test source rows must not overlap.

    Raises:
        FileNotFoundError: An output is missing (run the preprocessing stage first).
        DataValidationError: An output changed since preprocessing or has unexpected columns.
        DataLeakageError: The recorded train and test rows overlap.
    """
    paths = processed_paths(config)
    if not paths.metadata.is_file():
        raise FileNotFoundError(f"Preprocessing metadata not found: {paths.metadata}")
    try:
        metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
        recorded = metadata["outputs"]
        features, target = metadata["feature_columns"], metadata["target_column"]
        train_rows, test_rows = metadata["split"]["train_source_rows"], metadata["split"]["test_source_rows"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DataValidationError(f"Could not read preprocessing metadata {paths.metadata}: {exc}") from exc

    for name, path in (("train", paths.train), ("test", paths.test), ("preprocessor", paths.preprocessor)):
        if not path.is_file():
            raise FileNotFoundError(f"Preprocessing output not found: {path}")
        if file_sha256(path) != recorded.get(name, {}).get("sha256"):
            raise DataValidationError(
                f"{path.name} does not match the preprocessing metadata (checksum mismatch); "
                "run the preprocessing stage again"
            )

    shared = set(train_rows) & set(test_rows)
    if shared:
        raise DataLeakageError(f"{len(shared)} source row(s) are in both train and test")

    train, test = load_dataset(paths.train), load_dataset(paths.test)
    expected_columns = [*features, target]
    for name, frame in (("train", train), ("test", test)):
        if list(frame.columns) != expected_columns:
            raise DataValidationError(f"{name} columns {list(frame.columns)} differ from {expected_columns}")

    return ProcessedData(
        X_train=train[features],
        y_train=train[target],
        X_test=test[features],
        y_test=test[target],
        preprocessor=load_model(paths.preprocessor),
        metadata=metadata,
    )


@dataclass(frozen=True)
class PreprocessingOutput:
    paths: ProcessedPaths
    split: SplitData
    pipeline: Pipeline
    train: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def _output_entry(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "file": display_path(path),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "sha256": file_sha256(path),
    }


def _build_metadata(
    config: AppConfig,
    *,
    features: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    split: SplitData,
    pipeline: Pipeline,
    leakage_checks: dict[str, int | bool],
    train: pd.DataFrame,
    test: pd.DataFrame,
    paths: ProcessedPaths,
) -> dict[str, Any]:
    settings = config.preprocessing
    scaler = pipeline.named_steps["features"].named_transformers_.get("numeric")
    samples_seen = scaler.named_steps["scale"].n_samples_seen_ if scaler is not None else len(split.X_train)

    return {
        "dataset": config.data.dataset_name,
        "input": {
            "raw_file": display_path(config.raw_data_path),
            "sha256": file_sha256(config.raw_data_path),
            "validation_report": display_path(config.validation_report_path),
        },
        "target_column": config.data.target_column,
        "feature_columns": list(features.columns),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "split": {
            "method": "sklearn.model_selection.train_test_split",
            "test_size": settings.test_size,
            "random_state": settings.random_state,
            "stratify": settings.stratify,
            "train_rows": len(split.X_train),
            "test_rows": len(split.X_test),
            "train_class_distribution": class_distribution(split.y_train),
            "test_class_distribution": class_distribution(split.y_test),
            # 0-based row numbers of the raw file, in the order the rows appear in train.csv / test.csv
            "train_source_rows": [int(index) for index in split.X_train.index],
            "test_source_rows": [int(index) for index in split.X_test.index],
        },
        "preprocessing": {
            "pipeline": describe_pipeline(pipeline),
            "fitted_on": "train split only",
            "n_samples_seen": int(np.max(samples_seen)),
            "numeric_parameters": fitted_numeric_parameters(pipeline),
        },
        "leakage_checks": {**leakage_checks, "preprocessor_fitted_on_train_only": True},
        "outputs": {
            "train": _output_entry(paths.train, train),
            "test": _output_entry(paths.test, test),
            "preprocessor": {"file": display_path(paths.preprocessor), "sha256": file_sha256(paths.preprocessor)},
        },
        "versions": library_versions(),
    }


def run_preprocessing(config: AppConfig) -> PreprocessingOutput:
    """Run the preprocessing stage.

    Raises:
        FileNotFoundError: The raw data file does not exist (run ingestion first).
        DataValidationError: The raw data was not validated, failed validation or changed since.
        DataLeakageError: Train and test are not cleanly separated.
        PreprocessingError: Missing settings, an impossible split, or outputs cannot be written.
    """
    started = time.perf_counter()
    target = config.data.target_column
    if not target:
        raise PreprocessingError("data.target_column is not set in the config")
    settings = config.preprocessing
    paths = processed_paths(config)
    logger.info("Preprocessing started: dataset=%s, input=%s", config.data.dataset_name, display_path(config.raw_data_path))

    # 1. Load validated raw data only.
    frame = load_validated_dataset(config.raw_data_path, config.validation_report_path)
    logger.info("Loaded validated raw data: %d rows x %d columns", *frame.shape)

    # 2. Separate features and target.
    features, labels = split_features_target(frame, target)
    numeric, categorical = infer_feature_types(features)
    logger.info(
        "Features: %d numeric, %d categorical; target: %s", len(numeric), len(categorical), target
    )

    # 3. Split before fitting anything, then prove the sets are disjoint.
    split = stratified_split(
        features,
        labels,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=settings.stratify,
    )
    logger.info(
        "Split: train=%d rows, test=%d rows (test_size=%.2f, random_state=%d, stratify=%s)",
        len(split.X_train), len(split.X_test), settings.test_size, settings.random_state, settings.stratify,
    )
    logger.info(
        "Class distribution: train=%s, test=%s",
        class_distribution(split.y_train), class_distribution(split.y_test),
    )
    leakage_checks = check_no_leakage(split, target)
    logger.info("Leakage checks passed: target excluded from features, no rows shared between train and test")

    # 4. Fit on training rows only; transform test rows with the training statistics.
    pipeline = build_preprocessing_pipeline(numeric, categorical)
    train_features = pipeline.fit_transform(split.X_train)
    test_features = pipeline.transform(split.X_test)
    logger.info("Fitted preprocessing pipeline (imputer + StandardScaler) on %d training rows", len(split.X_train))

    train = pd.concat([train_features, split.y_train], axis=1)
    test = pd.concat([test_features, split.y_test], axis=1)

    # 5. Save processed datasets, the fitted pipeline and the preprocessing configuration.
    try:
        save_dataset(train, paths.train)
        save_dataset(test, paths.test)
        save_model(pipeline, paths.preprocessor)
        metadata = _build_metadata(
            config,
            features=features,
            numeric=numeric,
            categorical=categorical,
            split=split,
            pipeline=pipeline,
            leakage_checks=leakage_checks,
            train=train,
            test=test,
            paths=paths,
        )
        paths.metadata.parent.mkdir(parents=True, exist_ok=True)
        paths.metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise PreprocessingError(f"Could not write preprocessing outputs: {exc}") from exc

    logger.info(
        "Outputs: %s, %s, %s, %s",
        display_path(paths.train), display_path(paths.test),
        display_path(paths.preprocessor), display_path(paths.metadata),
    )
    logger.info("Preprocessing finished in %.2fs", time.perf_counter() - started)
    return PreprocessingOutput(
        paths=paths, split=split, pipeline=pipeline, train=train, test=test, metadata=metadata
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_stage_args("Split, scale and save the validated dataset.", argv)
    config = load_stage_config(args.config, "preprocessing.log")
    if config is None:
        return EXIT_ERROR

    try:
        run_preprocessing(config)
    except (FileNotFoundError, DataValidationError, DataLeakageError) as exc:
        logger.error("Preprocessing stopped: %s", exc)
        return EXIT_DATA_ERROR
    except PreprocessingError as exc:
        logger.error("Preprocessing failed: %s", exc)
        return EXIT_ERROR
    except Exception:
        logger.exception("Unexpected error during preprocessing")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
