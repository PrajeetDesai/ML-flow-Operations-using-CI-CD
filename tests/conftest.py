"""Shared test fixtures."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_core.config import AppConfig, load_config
from mlops_core.data.ingestion import fetch_wine_dataset
from mlops_core.data.schema import DatasetSchema, load_schema


@pytest.fixture(scope="session")
def project_config() -> AppConfig:
    return load_config(env={})


@pytest.fixture(scope="session")
def wine_schema(project_config: AppConfig) -> DatasetSchema:
    schema_file = project_config.data.schema_file
    assert schema_file is not None, "configs/config.yaml must set data.schema_file"
    return load_schema(schema_file)


@pytest.fixture
def wine_frame() -> pd.DataFrame:
    """Fresh copy of the real Wine dataset (bundled with scikit-learn)."""
    return fetch_wine_dataset()


def redirect_outputs(config: AppConfig, root: Path) -> AppConfig:
    """Copy of ``config`` with every output path inside ``root`` and MLflow tracking switched off.

    Tests must never log to the real tracking server; MLflow tests enable a local SQLite store instead.
    """
    paths = config.paths.model_copy(
        update={
            "raw_data_dir": root / "data" / "raw",
            "processed_data_dir": root / "data" / "processed",
            "artifacts_dir": root / "artifacts",
            "models_dir": root / "artifacts" / "models",
            "reports_dir": root / "artifacts" / "reports",
            "logs_dir": root / "logs",
            "prediction_log_dir": root / "data" / "monitoring" / "predictions",
            "model_cache_dir": root / "artifacts" / "model_cache",
        }
    )
    mlflow_settings = config.mlflow.model_copy(update={"enabled": False})
    return config.model_copy(update={"paths": paths, "mlflow": mlflow_settings})


def with_fast_models(config: AppConfig) -> AppConfig:
    """Smaller random forest so tests that train repeatedly stay quick (behaviour is unchanged)."""
    models: dict[str, dict[str, Any]] = {**config.training.models, "random_forest": {"n_estimators": 50}}
    return config.model_copy(update={"training": config.training.model_copy(update={"models": models})})


@pytest.fixture
def tmp_config(project_config: AppConfig, tmp_path: Path) -> AppConfig:
    """Project config with every output path redirected into tmp_path."""
    return redirect_outputs(project_config, tmp_path)


@pytest.fixture
def ingested_config(tmp_config: AppConfig) -> AppConfig:
    """tmp_config after a successful ingestion run (raw CSV + passed validation report in tmp_path)."""
    from mlops_core.pipelines.data_ingestion import run_data_ingestion

    run_data_ingestion(tmp_config)
    return tmp_config


@pytest.fixture
def preprocessed_config(ingested_config: AppConfig) -> AppConfig:
    """ingested_config after preprocessing, with a fast model configuration for training tests."""
    from mlops_core.pipelines.preprocessing import run_preprocessing

    run_preprocessing(ingested_config)
    return with_fast_models(ingested_config)


MODEL_NAME = "wine-classifier"


@pytest.fixture(scope="session")
def mlflow_store(project_config: AppConfig, tmp_path_factory: pytest.TempPathFactory):
    """Two complete training runs logged to a throwaway SQLite tracking store (never the real server).

    Returns (config, first, second): versions 1 and 2 of MODEL_NAME, version 2 holding the 'candidate'
    alias. Read-only: tests that change the registry work on a copy (see test_mlflow_registry.py).
    """
    from mlops_core.pipelines.data_ingestion import run_data_ingestion
    from mlops_core.pipelines.preprocessing import run_preprocessing
    from mlops_core.pipelines.training import run_training

    root = tmp_path_factory.mktemp("mlflow")
    config = with_fast_models(redirect_outputs(project_config, root))
    settings = config.mlflow.model_copy(
        update={
            "enabled": True,
            "tracking_uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
            "experiment_name": "test-wine-experiment",
            "registered_model_name": MODEL_NAME,
            "artifact_location": (root / "mlartifacts").as_uri(),
        }
    )
    config = config.model_copy(update={"mlflow": settings})
    run_data_ingestion(config)
    run_preprocessing(config)
    first, second = run_training(config), run_training(config)
    return config, first, second


def copy_tracking_store(config: AppConfig, directory: Path) -> AppConfig:
    """Copy of ``config`` whose SQLite tracking store is a private copy in ``directory``.

    The run artifacts are shared (they are only read), so tests can change the registry freely.
    """
    source = config.mlflow.tracking_uri.removeprefix("sqlite:///")
    copy = directory / "mlflow.db"
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(copy)) as dst:
        src.backup(dst)  # consistent copy, including anything still in the write-ahead log
    settings = config.mlflow.model_copy(update={"tracking_uri": f"sqlite:///{copy.as_posix()}"})
    return config.model_copy(update={"mlflow": settings})


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Small mixed-type dataset with a few missing values and a binary target."""
    rng = np.random.default_rng(42)
    size = 200
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size).astype(float),
            "income": rng.normal(50_000, 12_000, size),
            "segment": rng.choice(["a", "b", "c"], size),
            "target": rng.integers(0, 2, size),
        }
    )
    frame.loc[[3, 17], "age"] = np.nan
    frame.loc[[5], "segment"] = np.nan
    return frame
