from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_core.config import PROJECT_ROOT, load_config

MINIMAL_CONFIG = """
project: {name: test-project}
paths:
  raw_data_dir: data/raw
  processed_data_dir: data/processed
  artifacts_dir: artifacts
  models_dir: artifacts/models
  reports_dir: artifacts/reports
mlflow: {tracking_uri: "http://localhost:5000", experiment_name: test}
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_project_config_loads_and_resolves_paths():
    config = load_config(env={})
    assert config.project.name
    assert config.paths.raw_data_dir == PROJECT_ROOT / "data" / "raw"
    assert all(path.is_absolute() for _, path in config.paths)
    assert config.raw_data_path == PROJECT_ROOT / "data" / "raw" / "wine.csv"
    assert config.data.schema_file == PROJECT_ROOT / "configs" / "schemas" / "wine.yaml"


def test_defaults_apply_for_optional_sections(tmp_path):
    config = load_config(write_config(tmp_path, MINIMAL_CONFIG), env={})
    assert config.preprocessing.test_size == 0.2
    assert config.preprocessing.stratify is True
    assert config.api.port == 8080
    assert config.logging.level == "INFO"


def test_environment_overrides_yaml(tmp_path):
    env = {
        "MLFLOW_TRACKING_URI": "http://10.0.0.5:5000",
        "API_PORT": "9001",
        "LOG_LEVEL": "debug",
    }
    config = load_config(write_config(tmp_path, MINIMAL_CONFIG), env=env)
    assert config.mlflow.tracking_uri == "http://10.0.0.5:5000"
    assert config.api.port == 9001
    assert config.logging.level == "DEBUG"


def test_invalid_value_is_rejected(tmp_path):
    text = MINIMAL_CONFIG + "preprocessing: {test_size: 1.5}\n"
    with pytest.raises(ValidationError, match="test_size"):
        load_config(write_config(tmp_path, text), env={})


def test_unknown_or_stale_key_is_rejected(tmp_path):
    text = MINIMAL_CONFIG + "data: {test_size: 0.2}\n"  # test_size now lives under preprocessing
    with pytest.raises(ValidationError, match="test_size"):
        load_config(write_config(tmp_path, text), env={})


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml", env={})
