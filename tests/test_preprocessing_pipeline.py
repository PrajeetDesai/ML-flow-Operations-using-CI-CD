import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_core.config import PROJECT_ROOT
from mlops_core.data import DataValidationError, load_dataset
from mlops_core.models import load_model
from mlops_core.pipelines.preprocessing import processed_paths, run_preprocessing
from mlops_core.preprocessing import PreprocessingError

FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols", "flavanoids",
    "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
    "od280_od315_of_diluted_wines", "proline",
]


@pytest.fixture
def processed(ingested_config):
    return ingested_config, run_preprocessing(ingested_config)


def raw_split(config, output):
    """Unscaled raw rows for train and test, looked up via the row numbers in the metadata."""
    raw = load_dataset(config.raw_data_path)
    split = output.metadata["split"]
    return raw.loc[split["train_source_rows"], FEATURES], raw.loc[split["test_source_rows"], FEATURES]


def test_outputs_are_written(processed):
    config, output = processed
    paths = processed_paths(config)

    train, test = load_dataset(paths.train), load_dataset(paths.test)
    assert train.shape == (142, 14) and test.shape == (36, 14)
    assert list(train.columns) == FEATURES + ["target"]
    assert train["target"].dtype == np.int64
    assert paths.preprocessor.is_file()

    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert metadata["split"]["random_state"] == 42
    assert metadata["split"]["stratify"] is True
    assert metadata["preprocessing"]["n_samples_seen"] == 142
    assert metadata["leakage_checks"]["preprocessor_fitted_on_train_only"] is True
    assert metadata["outputs"]["train"]["rows"] == 142
    assert set(metadata["preprocessing"]["numeric_parameters"]) == set(FEATURES)


def test_scaler_is_fitted_on_training_rows_only(processed):
    config, output = processed
    raw_train, _ = raw_split(config, output)
    all_rows = load_dataset(config.raw_data_path)[FEATURES]
    scaler = output.pipeline.named_steps["features"].named_transformers_["numeric"].named_steps["scale"]

    np.testing.assert_allclose(scaler.mean_, raw_train.mean().to_numpy())
    np.testing.assert_allclose(scaler.scale_, raw_train.std(ddof=0).to_numpy())
    assert not np.allclose(scaler.mean_, all_rows.mean().to_numpy())  # full-data statistics were not used


def test_test_set_is_scaled_with_training_statistics(processed):
    config, output = processed
    raw_train, raw_test = raw_split(config, output)
    expected = (raw_test - raw_train.mean()) / raw_train.std(ddof=0)

    np.testing.assert_allclose(output.test[FEATURES].to_numpy(), expected.to_numpy(), atol=1e-9)
    np.testing.assert_allclose(output.train[FEATURES].mean(), 0, atol=1e-9)
    assert not np.allclose(output.test[FEATURES].mean(), 0, atol=1e-3)


def test_saved_preprocessor_reproduces_processed_test_set(processed):
    config, output = processed
    _, raw_test = raw_split(config, output)
    preprocessor = load_model(processed_paths(config).preprocessor)

    pd.testing.assert_frame_equal(preprocessor.transform(raw_test), output.test[FEATURES])


def test_rerun_produces_identical_files(processed):
    config, _ = processed
    paths = processed_paths(config)
    before = {name: path.read_bytes() for name, path in [("train", paths.train), ("test", paths.test), ("meta", paths.metadata)]}

    run_preprocessing(config)
    after = {name: path.read_bytes() for name, path in [("train", paths.train), ("test", paths.test), ("meta", paths.metadata)]}
    assert before == after


def test_different_random_state_changes_split(processed):
    config, output = processed
    settings = config.preprocessing.model_copy(update={"random_state": 7})
    other = run_preprocessing(config.model_copy(update={"preprocessing": settings}))
    assert other.metadata["split"]["test_source_rows"] != output.metadata["split"]["test_source_rows"]


def test_refuses_data_that_was_never_ingested(tmp_config):
    with pytest.raises(FileNotFoundError):
        run_preprocessing(tmp_config)


def test_refuses_data_changed_after_validation(ingested_config):
    raw = load_dataset(ingested_config.raw_data_path)
    raw.loc[0, "alcohol"] = 99.0
    raw.to_csv(ingested_config.raw_data_path, index=False)

    with pytest.raises(DataValidationError, match="changed since it was validated"):
        run_preprocessing(ingested_config)
    assert not processed_paths(ingested_config).train.exists()


def test_requires_target_column(ingested_config):
    data = ingested_config.data.model_copy(update={"target_column": None})
    with pytest.raises(PreprocessingError, match="target_column"):
        run_preprocessing(ingested_config.model_copy(update={"data": data}))


# ---------------------------------------------------------------- command line


def run_script(script, config_file):
    return subprocess.run(
        [sys.executable, f"scripts/{script}", "--config", str(config_file)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )


def test_cli_runs_after_ingestion_and_refuses_before(tmp_config, tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(tmp_config.model_dump(mode="json")), encoding="utf-8")

    refused = run_script("run_preprocessing.py", config_file)
    assert refused.returncode == 1
    assert "Preprocessing stopped" in refused.stderr

    assert run_script("run_ingestion.py", config_file).returncode == 0
    result = run_script("run_preprocessing.py", config_file)
    assert result.returncode == 0, result.stderr
    assert processed_paths(tmp_config).train.is_file()
    assert "Preprocessing finished" in (tmp_config.paths.logs_dir / "preprocessing.log").read_text(encoding="utf-8")
