"""Model registry: registration, version metadata and history, candidate/champion promotion, champion loading.

Runs against copies of the throwaway SQLite store from conftest.py (never the real server).
"""

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import MODEL_NAME, copy_tracking_store
from mlflow.tracking import MlflowClient

from mlops_core.config import PROJECT_ROOT
from mlops_core.data import load_dataset
from mlops_core.models import load_model
from mlops_core.pipelines.prediction import PredictionInputError, predict_frame
from mlops_core.pipelines.training import training_paths
from mlops_core.tracking.errors import RegistryLookupError
from mlops_core.tracking.model_registry import (
    CANDIDATE,
    CHAMPION,
    MODEL_DESCRIPTION,
    ModelRegistry,
    VersionInfo,
    decide_promotion,
)


@pytest.fixture
def store(mlflow_store, tmp_path):
    """(registry, config, first, second) on a private copy of the two-version store."""
    config, first, second = mlflow_store
    config = copy_tracking_store(config, tmp_path)
    settings = config.mlflow
    return ModelRegistry(settings, MlflowClient(settings.tracking_uri)), config, first, second


def raw_features(config) -> pd.DataFrame:
    return load_dataset(config.raw_data_path).drop(columns=[config.data.target_column])


# ---------------------------------------------------------------- registration and metadata


def test_training_registers_each_version_and_makes_the_newest_the_candidate(store):
    registry, _, first, second = store
    assert registry.aliases() == {CANDIDATE: "2"}
    assert [info.version for info in registry.history()] == ["1", "2"]
    assert (first.tracking.registered_model_version, second.tracking.registered_model_version) == ("1", "2")


def test_versions_carry_metrics_lineage_and_description(store):
    registry, _, _, second = store
    info = registry.get("2")
    selected = second.results["models"][second.selection.best]

    assert info.run_id == second.tracking.run_id
    assert info.model_type == second.selection.best
    assert info.description == second.selection.rationale
    assert info.metrics["test_f1"] == pytest.approx(selected["test"]["metrics"]["f1"])
    assert info.metrics["cv_f1_mean"] == pytest.approx(selected["cross_validation"]["f1"]["mean"])
    assert info.lineage["test_sha256"] == second.results["data"]["test_sha256"]
    assert info.lineage["model_sha256"] == second.results["model"]["sha256"]

    # the same values as registry tags, readable in the MLflow UI
    assert info.tags["metric.test_f1"] == f"{selected['test']['metrics']['f1']:.6f}"
    assert info.tags["model_type"] == second.selection.best
    assert info.tags["train_sha256"] == second.results["data"]["train_sha256"]
    assert "candidate" not in info.tags  # the old model-type tag clashed with the alias name
    assert registry.client.get_registered_model(MODEL_NAME).description == MODEL_DESCRIPTION


def test_unknown_version_or_model_is_a_lookup_error(store):
    registry, *_ = store
    with pytest.raises(RegistryLookupError):
        registry.get("99")
    other = ModelRegistry(registry.settings.model_copy(update={"registered_model_name": "no-such-model"}), registry.client)
    with pytest.raises(RegistryLookupError):
        other.aliases()


def test_sync_restores_metadata_tags(store):
    registry, *_ = store
    registry.client.delete_model_version_tag(MODEL_NAME, "1", "metric.test_f1")
    registry.client.set_model_version_tag(MODEL_NAME, "1", "candidate", "logistic_regression")  # legacy tag
    tags = registry.sync_metadata("1")
    current = registry.client.get_model_version(MODEL_NAME, "1").tags
    assert current["metric.test_f1"] == tags["metric.test_f1"]
    assert "candidate" not in current


# ---------------------------------------------------------------- promotion decisions (pure)


def version(number, test_f1=0.9, cv_f1=0.9, test_data="t1", train_data="r1") -> VersionInfo:
    return VersionInfo(
        name=MODEL_NAME, version=number, created=datetime.now(timezone.utc), run_id=None, aliases=(),
        description="", tags={}, model_type="logistic_regression",
        metrics={"test_f1": test_f1, "cv_f1_mean": cv_f1},
        lineage={"test_sha256": test_data, "train_sha256": train_data},
    )


@pytest.mark.parametrize(
    ("challenger", "champion", "metric", "min_improvement", "promote", "reason"),
    [
        (version("2"), None, "test_f1", 0.0, True, "no champion yet"),
        (version("2", test_f1=0.95), version("1"), "test_f1", 0.0, True, "beats champion version 1"),
        (version("2"), version("1"), "test_f1", 0.0, False, "does not beat"),  # a tie keeps the champion
        (version("2", test_f1=0.85), version("1"), "test_f1", 0.0, False, "does not beat"),
        (version("2", test_f1=0.91), version("1"), "test_f1", 0.01, False, "by more than 0.01"),
        (version("2", test_f1=0.95, test_data="t2"), version("1"), "test_f1", 0.0, False, "not comparable"),
        (version("2", cv_f1=0.95, test_data="t2"), version("1"), "cv_f1_mean", 0.0, True, "beats"),  # CV: train data
        (version("2", cv_f1=0.95, train_data="r2"), version("1"), "cv_f1_mean", 0.0, False, "different training data"),
        (version("1"), version("1"), "test_f1", 0.0, False, "already the champion"),
    ],
)
def test_promotion_rules(challenger, champion, metric, min_improvement, promote, reason):
    decision = decide_promotion(challenger, champion, metric=metric, min_improvement=min_improvement)
    assert decision.promote is promote
    assert reason in decision.reason


# ---------------------------------------------------------------- promotion in the registry


def test_first_promotion_makes_the_candidate_champion(store):
    registry, *_ = store
    decision = registry.promote()

    assert decision.promote and decision.challenger == "2" and decision.champion is None
    assert registry.aliases() == {CHAMPION: "2"}  # decided, so no longer a candidate
    tags = registry.get("2").tags
    assert tags["promotion_decision"] == "promoted"
    assert tags["promoted_over"] == "none"


def test_a_candidate_that_is_not_better_is_kept_out(store):
    registry, *_ = store
    registry.promote("1")  # first champion
    decision = registry.promote()  # version 2: same data, same scores

    assert not decision.promote
    assert registry.aliases() == {CHAMPION: "1", CANDIDATE: "2"}
    tags = registry.get("2").tags
    assert tags["promotion_decision"] == "rejected"
    assert "does not beat champion version 1" in tags["promotion_reason"]


def test_forced_promotion_and_rollback_keep_the_history(store):
    registry, *_ = store
    registry.promote("1")
    assert registry.promote("2", force=True).forced
    assert registry.aliases() == {CHAMPION: "2"}
    assert registry.get("1").tags["replaced_by"] == "2"
    assert registry.get("2").tags["promotion_decision"] == "forced"

    registry.promote("1", force=True)  # roll back
    assert registry.aliases() == {CHAMPION: "1"}
    first, second = registry.get("1").tags, registry.get("2").tags
    assert first["promoted_over"] == "2" and "retired_at" not in first
    assert second["replaced_by"] == "1"


def test_dry_run_changes_nothing(store):
    registry, *_ = store
    assert registry.promote(dry_run=True).promote
    assert registry.aliases() == {CANDIDATE: "2"}
    assert "promotion_decision" not in registry.get("2").tags


def test_promote_without_a_candidate_is_a_lookup_error(store):
    registry, *_ = store
    registry.promote()  # candidate 2 -> champion; the candidate alias is gone
    with pytest.raises(RegistryLookupError, match="no 'candidate' version"):
        registry.promote()


# ---------------------------------------------------------------- loading the champion


def test_champion_loads_and_predicts_like_the_saved_model(store):
    registry, config, *_ = store
    registry.promote()
    loaded = registry.load()

    assert (loaded.version, loaded.alias, loaded.uri) == ("2", CHAMPION, f"models:/{MODEL_NAME}/2")
    features = raw_features(config)
    local = load_model(training_paths(config).model)
    np.testing.assert_array_equal(loaded.model.predict(features), local.predict(features))

    result = predict_frame(loaded, load_dataset(config.raw_data_path))
    assert (result["prediction"] == local.predict(features)).all()
    assert set(result["model_version"]) == {"2"}


def test_loading_needs_a_champion(store):
    registry, *_ = store
    with pytest.raises(RegistryLookupError, match="no 'champion' version"):
        registry.load()
    assert registry.load(version="1").alias is None  # a pinned version loads without aliases


def test_prediction_input_must_have_the_feature_columns(store):
    registry, config, *_ = store
    loaded = registry.load(version="1")
    with pytest.raises(PredictionInputError, match="alcohol"):
        predict_frame(loaded, raw_features(config).drop(columns=["alcohol"]))


# ---------------------------------------------------------------- command lines


def run_script(script, store, *args):
    _, config, *_ = store
    config_file = Path(config.mlflow.tracking_uri.removeprefix("sqlite:///")).parent / "config.yaml"  # test's tmp_path
    config_file.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    # A real environment variable wins over .env, so the scripts use the test store, never the real server.
    env = {**os.environ, "MLFLOW_TRACKING_URI": config.mlflow.tracking_uri}
    return subprocess.run(
        [sys.executable, f"scripts/{script}", "--config", str(config_file), *args],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300, env=env,
    )


def test_registry_and_prediction_scripts(store, tmp_path):
    _, config, *_ = store
    output = tmp_path / "predictions.csv"

    no_champion = run_script("predict.py", store, "--input", str(config.raw_data_path), "--output", str(output))
    assert no_champion.returncode == 3
    assert "no 'champion' version" in no_champion.stderr

    promoted = run_script("model_registry.py", store, "promote")
    assert promoted.returncode == 0, promoted.stderr
    assert "Version 2 is now the champion" in promoted.stdout

    history = run_script("model_registry.py", store, "list")
    assert history.returncode == 0, history.stderr
    assert "champion" in history.stdout and "2 version(s)" in history.stdout

    predicted = run_script("predict.py", store, "--input", str(config.raw_data_path), "--output", str(output))
    assert predicted.returncode == 0, predicted.stderr
    local = load_model(training_paths(config).model)
    assert (load_dataset(output)["prediction"] == local.predict(raw_features(config))).all()
