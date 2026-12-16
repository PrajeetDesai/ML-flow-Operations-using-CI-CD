"""Project configuration: YAML file + environment variable overrides, validated with Pydantic."""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# Environment variable -> (config section, key) it overrides.
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "MLFLOW_TRACKING_URI": ("mlflow", "tracking_uri"),
    "MLFLOW_EXPERIMENT_NAME": ("mlflow", "experiment_name"),
    "API_HOST": ("api", "host"),
    "API_PORT": ("api", "port"),
    "LOG_LEVEL": ("logging", "level"),
}


class _Section(BaseModel):
    """Config sections reject unknown keys, so typos and stale settings fail loudly."""

    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Section):
    name: str


class PathsConfig(_Section):
    raw_data_dir: Path
    processed_data_dir: Path
    artifacts_dir: Path
    models_dir: Path
    reports_dir: Path
    logs_dir: Path = Path("logs")
    # Where the API appends every prediction (the monitoring input); one JSON Lines file per UTC day
    prediction_log_dir: Path = Path("data/monitoring/predictions")
    # Verified local copies of registry model versions, so each is downloaded only once
    model_cache_dir: Path = Path("artifacts/model_cache")

    def resolved(self, root: Path) -> PathsConfig:
        """Return a copy with every relative path made absolute against ``root``."""
        return self.model_copy(
            update={name: value if value.is_absolute() else root / value for name, value in self}
        )


class DataConfig(_Section):
    dataset_name: str = "wine"
    raw_data_file: str = "wine.csv"
    schema_file: Path | None = None
    target_column: str | None = None


class PreprocessingConfig(_Section):
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42
    stratify: bool = True


class TrainingConfig(_Section):
    cv_folds: int = Field(default=5, ge=2)
    selection_metric: Literal["accuracy", "precision", "recall", "f1"] = "f1"
    random_state: int = 42
    # Candidate name -> hyperparameters. Order matters: earlier (simpler) models win exact ties.
    models: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {"logistic_regression": {}, "random_forest": {}}, min_length=1
    )


class PromotionConfig(_Section):
    """When a registered candidate may replace the champion (higher is better for every metric)."""

    metric: Literal[
        "test_accuracy", "test_precision", "test_recall", "test_f1",
        "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean",
    ] = "test_f1"
    min_improvement: float = Field(default=0.0, ge=0, lt=1)


class MLflowConfig(_Section):
    enabled: bool = True
    tracking_uri: str
    experiment_name: str
    registered_model_name: str | None = None
    # Artifact store for a newly created experiment; only needed for local tracking URIs.
    artifact_location: str | None = None
    promotion: PromotionConfig = Field(default_factory=PromotionConfig)


class ModelLoadingConfig(_Section):
    """How the API loads the champion from the tracking server, and what it does when that fails."""

    # Attempts at startup; only temporary failures (server unreachable, download failed) are retried
    attempts: int = Field(default=3, ge=1, le=10)
    # Wait before the 2nd attempt; doubles before each further one, up to max_backoff_seconds
    initial_backoff_seconds: float = Field(default=2.0, ge=0)
    max_backoff_seconds: float = Field(default=30.0, ge=0)
    # Each MLflow HTTP request gives up after this long without data (MLflow's default: 120)
    request_timeout_seconds: int = Field(default=30, ge=1)
    # MLflow's own retries of a failed HTTP request (MLflow's default: 7)
    http_max_retries: int = Field(default=2, ge=0)
    # After startup, while no model is loaded, a request retries the load at most this often
    retry_interval_seconds: float = Field(default=30.0, ge=0)
    # Keep downloaded versions in paths.model_cache_dir (a restart then downloads nothing)
    cache: bool = True


class APIConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    model_loading: ModelLoadingConfig = Field(default_factory=ModelLoadingConfig)


class MonitoringConfig(_Section):
    """Data and prediction monitoring (Evidently): what to compare and when to raise an alert."""

    # Dataset drift: at least this share of the feature columns drifted
    drift_share_threshold: float = Field(default=0.5, gt=0, le=1)
    # The API logs every prediction to paths.prediction_log_dir
    log_predictions: bool = True
    # Monitor the predictions logged in the last N days
    window_days: int = Field(default=7, ge=1)
    # Fewer valid rows than this: drift tests are unreliable, so they are skipped
    min_rows: int = Field(default=30, ge=1)
    # Data-quality alert when more than this share of rows breaks the data contract
    max_invalid_share: float = Field(default=0.05, ge=0, le=1)
    # Report folders to keep (each run writes ~12 MB of HTML); older ones are deleted
    keep_runs: int = Field(default=30, ge=1)


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("level", mode="before")
    @classmethod
    def _uppercase(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value


class AppConfig(_Section):
    project: ProjectConfig
    paths: PathsConfig
    mlflow: MLflowConfig
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @property
    def raw_data_path(self) -> Path:
        """Location of the ingested raw dataset file."""
        return self.paths.raw_data_dir / self.data.raw_data_file

    @property
    def validation_report_path(self) -> Path:
        """JSON validation report written by the ingestion stage for the raw dataset."""
        return (
            self.paths.reports_dir / "data_validation" / f"{self.data.dataset_name}_validation_report.json"
        )


def _apply_env_overrides(raw: dict[str, Any], env: Mapping[str, str]) -> None:
    for variable, (section, key) in ENV_OVERRIDES.items():
        value = env.get(variable)
        if value:
            section_data = raw.get(section) or {}
            section_data[key] = value
            raw[section] = section_data


def load_config(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load, override and validate the project configuration.

    Args:
        path: YAML file to read. Defaults to ``$MLOPS_CONFIG_PATH`` or ``configs/config.yaml``.
            Relative paths are resolved from the project root.
        env: Environment mapping used for overrides. Defaults to ``os.environ``.

    Raises:
        FileNotFoundError: The config file does not exist.
        ValueError: The file is not a YAML mapping.
        pydantic.ValidationError: A value is missing or invalid.
    """
    env = os.environ if env is None else env
    config_path = Path(path or env.get("MLOPS_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    _apply_env_overrides(raw, env)
    config = AppConfig.model_validate(raw)

    schema_file = config.data.schema_file
    if schema_file is not None and not schema_file.is_absolute():
        schema_file = PROJECT_ROOT / schema_file
    return config.model_copy(
        update={
            "paths": config.paths.resolved(PROJECT_ROOT),
            "data": config.data.model_copy(update={"schema_file": schema_file}),
        }
    )


def load_env_file() -> None:
    """Load the project's ``.env`` into the environment; variables that are already set win."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Application-wide config: loads ``.env`` (without overriding real env vars), then the YAML."""
    load_env_file()
    return load_config()
