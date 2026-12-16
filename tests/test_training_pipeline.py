import json
import subprocess
import sys

import numpy as np
import pytest
import yaml
from conftest import redirect_outputs, with_fast_models
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from mlops_core.config import PROJECT_ROOT
from mlops_core.data import DataValidationError, load_dataset
from mlops_core.models import TrainingError, build_model, load_model
from mlops_core.pipelines.data_ingestion import run_data_ingestion
from mlops_core.pipelines.preprocessing import load_processed_data, processed_paths, run_preprocessing
from mlops_core.pipelines.training import run_training, training_paths
from mlops_core.preprocessing import DataLeakageError, build_preprocessing_pipeline


@pytest.fixture(scope="module")
def trained(project_config, tmp_path_factory):
    """One full ingestion -> preprocessing -> training run shared by the read-only tests below."""
    config = with_fast_models(redirect_outputs(project_config, tmp_path_factory.mktemp("training")))
    run_data_ingestion(config)
    run_preprocessing(config)
    return config, run_training(config)


def raw_rows(config, split_name):
    """Unscaled raw feature rows of the train or test split, in processed-file order."""
    metadata = json.loads(processed_paths(config).metadata.read_text(encoding="utf-8"))
    raw = load_dataset(config.raw_data_path)
    rows = raw.loc[metadata["split"][f"{split_name}_source_rows"]]
    return rows[metadata["feature_columns"]], rows[metadata["target_column"]]


# ---------------------------------------------------------------- outputs and metrics


def test_outputs_are_written(trained):
    config, output = trained
    paths = training_paths(config)
    assert paths.model.is_file() and paths.metrics.is_file() and paths.report.is_file()

    results = json.loads(paths.metrics.read_text(encoding="utf-8"))
    assert set(results["models"]) == {"logistic_regression", "random_forest"}
    for model in results["models"].values():
        assert set(model["test"]["metrics"]) == {"accuracy", "precision", "recall", "f1"}
        assert len(model["cross_validation"]["f1"]["folds"]) == 5
        assert sum(map(sum, model["test"]["confusion_matrix"])) == 36
        assert {"0", "1", "2", "macro avg"} <= set(model["test"]["classification_report"])
    assert results["leakage_checks"]["test_set_used_for_selection"] is False

    report = paths.report.read_text(encoding="utf-8")
    assert "## Cross-validation on the training set" in report
    assert "### Confusion matrix (test set)" in report


def test_scores_file_summarises_the_metrics(trained):
    config, output = trained
    scores = json.loads(training_paths(config).scores.read_text(encoding="utf-8"))
    best = output.selection.best
    models = output.results["models"]

    assert scores["selected_model"] == best
    assert scores["test"] == models[best]["test"]["metrics"]
    assert scores["cv"] == {name: values["mean"] for name, values in models[best]["cross_validation"].items()}
    assert scores["candidates"] == {
        name: {"cv_f1": details["cross_validation"]["f1"]["mean"], "test_f1": details["test"]["metrics"]["f1"]}
        for name, details in models.items()
    }


def test_run_record_says_when_mlflow_was_off(trained):
    config, _ = trained
    record = json.loads(training_paths(config).mlflow_run.read_text(encoding="utf-8"))
    assert record["tracked"] is False


def test_selection_follows_cross_validation_not_test_scores(trained):
    _, output = trained
    cv_f1 = {name: result.cross_validation["f1"]["mean"] for name, result in output.candidates.items()}
    assert output.selection.best == max(cv_f1, key=cv_f1.get)
    assert output.results["selection"]["selected_model"] == output.selection.best


def test_cv_matches_fully_refit_preprocessing_per_fold(trained):
    """Per-fold rescaling of processed data == rebuilding the preprocessing from raw rows in each fold."""
    config, output = trained
    raw_features, raw_labels = raw_rows(config, "train")
    estimator = build_model("logistic_regression", config.training.models["logistic_regression"], random_state=42)
    reference = Pipeline([
        ("preprocessing", build_preprocessing_pipeline(list(raw_features.columns))),
        ("classifier", clone(estimator)),
    ])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    expected = cross_val_score(reference, raw_features, raw_labels, cv=folds, scoring="f1_macro")

    recorded = output.candidates["logistic_regression"].cross_validation["f1"]["folds"]
    np.testing.assert_allclose(recorded, expected, atol=1e-6)


def test_saved_model_predicts_from_raw_features(trained):
    config, output = trained
    model = load_model(training_paths(config).model)
    raw_features, raw_labels = raw_rows(config, "test")
    processed = load_processed_data(config)

    best = output.candidates[output.selection.best].estimator
    np.testing.assert_array_equal(model.predict(raw_features), best.predict(processed.X_test))
    recorded = output.results["models"][output.selection.best]["test"]["metrics"]["accuracy"]
    assert accuracy_score(raw_labels, model.predict(raw_features)) == pytest.approx(recorded, abs=1e-6)


# ---------------------------------------------------------------- reproducibility


def test_rerun_produces_identical_outputs(preprocessed_config):
    paths = training_paths(preprocessed_config)
    outputs = (paths.metrics, paths.scores, paths.report, paths.model, paths.mlflow_run)
    run_training(preprocessed_config)
    first = [path.read_bytes() for path in outputs]
    run_training(preprocessed_config)
    assert [path.read_bytes() for path in outputs] == first


# ---------------------------------------------------------------- refusals


def test_requires_preprocessing_outputs(ingested_config):
    with pytest.raises(FileNotFoundError, match="Preprocessing metadata not found"):
        run_training(ingested_config)


def test_refuses_processed_data_changed_after_preprocessing(preprocessed_config):
    train_file = processed_paths(preprocessed_config).train
    with train_file.open("a", encoding="utf-8") as handle:
        handle.write("\n")  # pandas would read the same rows; the checksum still catches the edit
    with pytest.raises(DataValidationError, match="checksum mismatch"):
        run_training(preprocessed_config)


def test_refuses_overlapping_train_and_test_rows(preprocessed_config):
    metadata_file = processed_paths(preprocessed_config).metadata
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["split"]["test_source_rows"].append(metadata["split"]["train_source_rows"][0])
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(DataLeakageError, match="in both train and test"):
        run_training(preprocessed_config)


@pytest.mark.parametrize(
    ("models", "message"),
    [({"svm": {}}, "Unknown model 'svm'"), ({"random_forest": {"trees": 5}}, "Invalid hyperparameters")],
)
def test_invalid_model_configuration(preprocessed_config, models, message):
    training = preprocessed_config.training.model_copy(update={"models": models})
    with pytest.raises(TrainingError, match=message):
        run_training(preprocessed_config.model_copy(update={"training": training}))


# ---------------------------------------------------------------- command line


def run_script(script, config_file):
    return subprocess.run(
        [sys.executable, f"scripts/{script}", "--config", str(config_file)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )


def test_cli_full_chain(tmp_config, tmp_path):
    config = with_fast_models(tmp_config)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")

    refused = run_script("run_training.py", config_file)
    assert refused.returncode == 1
    assert "Training stopped" in refused.stderr

    for script in ("run_ingestion.py", "run_preprocessing.py", "run_training.py"):
        result = run_script(script, config_file)
        assert result.returncode == 0, f"{script}: {result.stderr}"
    assert training_paths(config).model.is_file()
    assert "Training finished" in (config.paths.logs_dir / "training.log").read_text(encoding="utf-8")
