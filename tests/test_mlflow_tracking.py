"""MLflow integration, tested against a temporary SQLite tracking store (never the real server)."""

import json
import os
import subprocess
import sys

import mlflow.sklearn
import numpy as np
import pytest
from conftest import MODEL_NAME
from mlflow.tracking import MlflowClient

from mlops_core.config import PROJECT_ROOT
from mlops_core.models import load_model
from mlops_core.pipelines.preprocessing import load_processed_data
from mlops_core.pipelines.training import _input_example, run_training, training_paths
from mlops_core.tracking.errors import TrackingError
from mlops_core.tracking.server import (
    build_backend_store_uri,
    build_server_command,
    build_server_env,
    check_postgres,
    mask_password,
    workers_from_env,
)


@pytest.fixture(scope="module")
def tracked(mlflow_store):
    """Two complete training runs logged to a throwaway SQLite tracking store (see conftest.py)."""
    config, first, second = mlflow_store
    return config, first, second, MlflowClient(config.mlflow.tracking_uri)


def child_runs(client, parent):
    return client.search_runs(
        [parent.tracking.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent.tracking.run_id}'"
    )


def test_every_training_run_is_tracked(tracked):
    _, first, second, client = tracked
    experiment = client.get_experiment_by_name("test-wine-experiment")
    parents = client.search_runs([experiment.experiment_id], filter_string="tags.stage = 'training'")

    assert {run.info.run_id for run in parents} == {first.tracking.run_id, second.tracking.run_id}
    assert all(run.info.status == "FINISHED" for run in parents)
    for output in (first, second):
        assert {run.info.run_name for run in child_runs(client, output)} == {"logistic_regression", "random_forest"}


def test_parent_run_records_settings_metrics_and_lineage(tracked):
    config, first, _, client = tracked
    run = client.get_run(first.tracking.run_id)
    best = first.selection.best

    assert run.data.params["selected_model"] == best
    assert run.data.params["cv_folds"] == "5"
    assert run.data.params["random_state"] == "42"
    for metric, value in first.results["models"][best]["test"]["metrics"].items():
        assert run.data.metrics[f"test_{metric}"] == pytest.approx(value)
    assert run.data.tags["train_sha256"] == first.results["data"]["train_sha256"]
    assert run.data.tags["model_sha256"] == first.results["model"]["sha256"]
    assert {dataset.dataset.name for dataset in run.inputs.dataset_inputs} == {"wine-train", "wine-test"}


def test_candidate_runs_record_hyperparameters_and_metrics(tracked):
    _, first, _, client = tracked
    runs = {run.info.run_name: run for run in child_runs(client, first)}
    forest = runs["random_forest"]

    assert forest.data.params["n_estimators"] == "50"
    assert forest.data.params["random_state"] == "42"
    recorded = first.results["models"]["random_forest"]
    assert forest.data.metrics["cv_f1_mean"] == pytest.approx(recorded["cross_validation"]["f1"]["mean"])
    assert forest.data.metrics["test_accuracy"] == pytest.approx(recorded["test"]["metrics"]["accuracy"])
    assert len(client.get_metric_history(forest.info.run_id, "cv_f1_fold")) == 5
    assert forest.data.tags["selected"] == str(first.selection.best == "random_forest").lower()


def test_reports_and_evaluation_artifacts_are_logged(tracked):
    _, first, _, client = tracked
    reports = {item.path for item in client.list_artifacts(first.tracking.run_id, "reports")}
    assert {
        "reports/metrics.json", "reports/model_comparison.md",
        "reports/preprocessing_config.json", "reports/wine_validation_report.json",
    } <= reports

    candidate = child_runs(client, first)[0]
    evaluation = {item.path for item in client.list_artifacts(candidate.info.run_id, "evaluation")}
    assert evaluation == {
        "evaluation/confusion_matrix.json",
        "evaluation/classification_report.json",
        "evaluation/classification_report.txt",
    }


def test_each_run_registers_a_new_model_version(tracked):
    _, first, second, client = tracked
    # the store may hand back versions as int or str depending on backend
    versions = {str(v.version): v for v in client.search_model_versions(f"name = '{MODEL_NAME}'")}

    assert (first.tracking.registered_model_version, second.tracking.registered_model_version) == ("1", "2")
    assert set(versions) == {"1", "2"}
    assert versions["1"].run_id == first.tracking.run_id
    assert versions["2"].tags["model_type"] == second.selection.best
    assert "test set was not used" in versions["2"].description


def test_registered_model_predicts_like_the_saved_model(tracked):
    config, _, _, _ = tracked
    local = load_model(training_paths(config).model)
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    registered = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/1")

    example = _input_example(load_processed_data(config), rows=10)
    np.testing.assert_array_equal(registered.predict(example), local.predict(example))


def test_run_details_file_and_reproducible_metrics(tracked):
    config, first, second, _ = tracked
    details = json.loads(training_paths(config).mlflow_run.read_text(encoding="utf-8"))
    assert details["tracked"] is True
    assert details["run_id"] == second.tracking.run_id
    assert details["registered_model_version"] == "2"
    assert first.results == second.results  # tracking does not affect the deterministic outputs


def test_unreachable_server_stops_before_training(preprocessed_config):
    settings = preprocessed_config.mlflow.model_copy(update={"enabled": True, "tracking_uri": "http://127.0.0.1:9"})
    with pytest.raises(TrackingError, match="not reachable"):
        run_training(preprocessed_config.model_copy(update={"mlflow": settings}))
    assert not training_paths(preprocessed_config).model.exists()


# ---------------------------------------------------------------- tracking server helpers


def test_backend_store_uri_encodes_credentials():
    env = {"POSTGRES_USER": "mlflow", "POSTGRES_PASSWORD": "p@ss:w/rd", "POSTGRES_HOST": "db", "POSTGRES_PORT": "5433", "POSTGRES_DB": "mlflow"}
    uri = build_backend_store_uri(env)
    assert uri == "postgresql+psycopg://mlflow:p%40ss%3Aw%2Frd@db:5433/mlflow"
    assert mask_password(uri) == "postgresql+psycopg://mlflow:***@db:5433/mlflow"


@pytest.mark.parametrize("password", ["", "change-me"])
def test_backend_store_uri_requires_a_password(password):
    with pytest.raises(ValueError, match="POSTGRES_PASSWORD"):
        build_backend_store_uri({"POSTGRES_PASSWORD": password})


def test_server_command_uses_file_uri_for_artifacts(tmp_path):
    command = build_server_command(tmp_path / "my artifacts", "127.0.0.1", 5000)
    assert command[1:4] == ["-m", "mlflow", "server"]
    destination = command[command.index("--artifacts-destination") + 1]
    assert destination.startswith("file:///") and "my%20artifacts" in destination


def test_backend_uri_with_password_goes_in_the_environment_not_the_command(tmp_path):
    uri = "postgresql+psycopg://u:secret@h:5432/d"
    command = build_server_command(tmp_path, "127.0.0.1", 5000)
    env = build_server_env(uri, {"PATH": "x"})

    assert "--backend-store-uri" not in command and not any("secret" in part for part in command)
    assert env == {"PATH": "x", "MLFLOW_BACKEND_STORE_URI": uri}


def test_server_workers_default_to_two_and_follow_mlflow_workers():
    """MLflow's own default (4 workers of ~220 MB) starved a low-memory machine; the launcher uses 2."""
    assert workers_from_env({}) == 2
    assert workers_from_env({"MLFLOW_WORKERS": " 3 "}) == 3
    for invalid in ("0", "-1", "two", "1.5"):
        with pytest.raises(ValueError, match="MLFLOW_WORKERS"):
            workers_from_env({"MLFLOW_WORKERS": invalid})
    command = build_server_command(PROJECT_ROOT, "127.0.0.1", 5000, workers_from_env({}))
    assert command[command.index("--workers") + 1] == "2"


@pytest.mark.parametrize("workers", ["1", "3"])
def test_start_script_passes_the_worker_count(workers):
    # A real environment variable wins over .env, so the result does not depend on the local .env
    result = subprocess.run(
        [sys.executable, "scripts/start_mlflow_server.py", "--print-command"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "POSTGRES_PASSWORD": "x", "MLFLOW_WORKERS": workers},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.rstrip().endswith(f"--workers {workers}")


def test_start_script_rejects_an_invalid_worker_count():
    result = subprocess.run(
        [sys.executable, "scripts/start_mlflow_server.py", "--print-command"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "POSTGRES_PASSWORD": "x", "MLFLOW_WORKERS": "zero"},
    )
    assert result.returncode == 2
    assert "MLFLOW_WORKERS must be a whole number" in result.stderr


def test_unreachable_postgres_gives_a_clear_error():
    env = {"POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": "9", "POSTGRES_PASSWORD": "x"}
    with pytest.raises(ConnectionError, match="PostgreSQL is not reachable"):
        check_postgres(env, timeout=3)


def test_start_script_masks_the_password():
    secret = "Sup3rSecretValue"
    result = subprocess.run(
        [sys.executable, "scripts/start_mlflow_server.py", "--print-command"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "POSTGRES_PASSWORD": secret},
    )
    assert result.returncode == 0, result.stderr
    assert "MLFLOW_BACKEND_STORE_URI=postgresql+psycopg://" in result.stdout and ":***@" in result.stdout
    assert secret not in result.stdout + result.stderr
