import pytest

from mlops_core.monitoring.drift import build_drift_report, save_report_html, summarize_drift


@pytest.fixture
def frames(sample_frame):
    reference = sample_frame.drop(columns=["target"])
    shifted = reference.copy()
    shifted["income"] = shifted["income"] * 3  # strong drift in one of three columns
    return reference, shifted


def test_no_drift_against_itself(frames):
    reference, _ = frames
    summary = summarize_drift(build_drift_report(reference, reference.copy()))
    assert summary.drifted_columns == 0
    assert not summary.dataset_drift


def test_detects_drifted_column(frames):
    reference, shifted = frames
    summary = summarize_drift(
        build_drift_report(reference, shifted, drift_share_threshold=0.3),
        drift_share_threshold=0.3,
    )
    assert summary.drifted_columns >= 1
    assert summary.dataset_drift


def test_report_saved_as_html(tmp_path, frames):
    reference, shifted = frames
    path = save_report_html(build_drift_report(reference, shifted), tmp_path / "reports" / "drift.html")
    assert path.is_file()
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")


# ================================================================ prediction log, current data, Evidently
# monitoring pipeline (scripts/run_monitoring.py). The pipeline tests run on a private copy of the
# project's pipeline outputs (ingestion, preprocessing, training without MLflow).

import json  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from conftest import redirect_outputs, with_fast_models  # noqa: E402

from mlops_core.models import load_model  # noqa: E402
from mlops_core.monitoring.current_data import (  # noqa: E402
    MonitoringDataError,
    check_current_data,
    load_current_file,
)
from mlops_core.monitoring.prediction_log import (  # noqa: E402
    PredictionLogWriter,
    log_file_name,
    prediction_records,
    read_prediction_log,
)
from mlops_core.pipelines import monitoring  # noqa: E402
from mlops_core.pipelines.preprocessing import processed_paths  # noqa: E402
from mlops_core.pipelines.training import training_paths  # noqa: E402

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols", "flavanoids",
    "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue", "od280_od315_of_diluted_wines", "proline",
]


def log_rows(writer, rows, labels, probabilities, *, now=NOW, request_id="r1", version="5"):
    records = prediction_records(
        rows=rows, labels=labels, probabilities=probabilities, model_name="wine-classifier",
        model_version=version, model_alias="champion", request_id=request_id, timestamp=now,
    )
    return writer.write(records, now=now)


# ---------------------------------------------------------------- prediction log


def test_prediction_log_round_trip(tmp_path):
    writer = PredictionLogWriter(tmp_path)
    sample = dict.fromkeys(FEATURES, 1.0)
    path = log_rows(writer, [sample, sample], [0, 2], [{"0": 0.9, "1": 0.1, "2": 0.0}, {"0": 0.2, "1": 0.1, "2": 0.7}])

    assert path.name == "predictions-2026-12-14.jsonl"
    log = read_prediction_log(tmp_path)
    frame = log.frame
    assert list(frame["prediction"]) == [0, 2]
    assert list(frame["confidence"]) == [0.9, 0.7]
    assert list(frame["probability_2"]) == [0.0, 0.7]
    assert (frame[FEATURES] == 1.0).all().all()
    assert set(frame["request_id"]) == {"r1"} and set(frame["model_version"]) == {"5"}
    assert log.unreadable_records == 0


def test_bad_log_lines_are_counted_not_fatal(tmp_path):
    writer = PredictionLogWriter(tmp_path)
    path = log_rows(writer, [dict.fromkeys(FEATURES, 1.0)], [1], [{"0": 0.0, "1": 1.0, "2": 0.0}])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"truncated": \n[1, 2]\n\n"text"\n')

    log = read_prediction_log(tmp_path)
    assert len(log.frame) == 1
    assert log.unreadable_records == 3


def test_window_keeps_recent_records_only(tmp_path):
    writer = PredictionLogWriter(tmp_path)
    for days_ago in (0, 3, 10):
        stamp = NOW - timedelta(days=days_ago)
        log_rows(writer, [dict.fromkeys(FEATURES, float(days_ago))], [0], [{"0": 1.0}], now=stamp)

    assert sorted(read_prediction_log(tmp_path, days=7, now=NOW).frame["alcohol"]) == [0.0, 3.0]
    assert len(read_prediction_log(tmp_path, now=NOW).frame) == 3
    assert len(read_prediction_log(tmp_path / "missing", days=7).frame) == 0


def test_concurrent_requests_do_not_interleave_records(tmp_path):
    writer = PredictionLogWriter(tmp_path)
    rows = [dict.fromkeys(FEATURES, 2.5)] * 20

    def write_requests(worker):
        for request in range(10):
            log_rows(writer, rows, [1] * 20, [{"0": 0.0, "1": 1.0, "2": 0.0}] * 20, request_id=f"{worker}-{request}")

    threads = [threading.Thread(target=write_requests, args=(worker,)) for worker in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    log = read_prediction_log(tmp_path)
    assert log.unreadable_records == 0
    assert len(log.frame) == 6 * 10 * 20
    assert log.frame.groupby("request_id").size().eq(20).all()


def test_non_finite_values_are_not_written(tmp_path):
    writer = PredictionLogWriter(tmp_path)
    with pytest.raises(ValueError):
        log_rows(writer, [dict.fromkeys(FEATURES, float("nan"))], [0], [{"0": 1.0}])
    assert not (tmp_path / log_file_name(NOW)).exists() or (tmp_path / log_file_name(NOW)).stat().st_size == 0


# ---------------------------------------------------------------- current data checks


def check(frame, wine_schema):
    return check_current_data(frame, schema=wine_schema, features=FEATURES, classes=[0, 1, 2], source="test")


def test_every_kind_of_invalid_value_is_reported(wine_schema):
    good = dict.fromkeys(FEATURES, 2.0)
    frame = pd.DataFrame(
        [
            good,
            {**good, "alcohol": "abc"},
            {**good, "alcohol": None},
            {**good, "alcohol": "  "},
            {**good, "ash": -1.0},
            {**good, "alcohol": 150.0},
            {**good, "hue": float("inf")},
            {**good, "proline": True},
        ],
        dtype=object,
    )
    frame["prediction"] = [0, 1, 2, 0, 1, 2, 0, 1]
    current = check(frame, wine_schema)

    assert current.problems == {
        "alcohol": {"missing": 2, "non_numeric": 1, "above_max": 1},
        "ash": {"below_min": 1},
        "hue": {"non_finite": 1},
        "proline": {"non_numeric": 1},
    }
    assert current.total_rows == 8 and current.invalid_rows == 7 and len(current.valid) == 1
    assert list(current.invalid_reasons)[1:3] == ["alcohol: non_numeric", "alcohol: missing"]
    examples = current.invalid_examples()
    assert list(examples["alcohol"])[:2] == ["abc", None]  # exported as read, not as parsed
    assert current.rows.loc[5, "alcohol"] == 150.0  # out of range: kept for the quality report
    assert np.isnan(current.rows.loc[1, "alcohol"])  # unusable: NaN


def test_predictions_and_confidences_are_checked(wine_schema):
    frame = pd.DataFrame([dict.fromkeys(FEATURES, 2.0)] * 5)
    frame["prediction"] = [0, 7, None, "x", 2]
    frame["confidence"] = [0.9, 0.8, 1.5, -0.1, None]
    current = check(frame, wine_schema)

    assert current.problems == {
        "prediction": {"missing": 1, "not_a_class": 2},
        "confidence": {"below_min": 1, "above_max": 1},
    }
    assert len(current.valid) == 5  # features are fine
    assert list(current.predictions["prediction"]) == [0, 2]
    assert current.rows["confidence"].isna().sum() == 3  # out of [0, 1] or missing


def test_missing_feature_columns_cannot_be_monitored(wine_schema):
    frame = pd.DataFrame([dict.fromkeys(FEATURES[:-1], 2.0)])
    with pytest.raises(MonitoringDataError, match="proline"):
        check(frame, wine_schema)


def test_empty_data(wine_schema):
    current = check(pd.DataFrame(), wine_schema)
    assert current.total_rows == 0 and current.invalid_share == 0


def test_unreadable_current_files(tmp_path):
    with pytest.raises(MonitoringDataError, match="not found"):
        load_current_file(tmp_path / "missing.csv")
    (tmp_path / "data.txt").write_text("a,b\n1,2\n")
    with pytest.raises(MonitoringDataError, match="Could not read"):
        load_current_file(tmp_path / "data.txt")


# ---------------------------------------------------------------- monitoring pipeline


@pytest.fixture(scope="module")
def pipeline_config(project_config, tmp_path_factory):
    """Ingestion, preprocessing and training outputs in a private folder (no MLflow)."""
    from mlops_core.pipelines.data_ingestion import run_data_ingestion
    from mlops_core.pipelines.preprocessing import run_preprocessing
    from mlops_core.pipelines.training import run_training

    config = with_fast_models(redirect_outputs(project_config, tmp_path_factory.mktemp("monitoring")))
    run_data_ingestion(config)
    run_preprocessing(config)
    run_training(config)
    return config


@pytest.fixture
def config(pipeline_config, tmp_path):
    """pipeline_config with this test's own monitoring reports and prediction log."""
    reports = tmp_path / "reports"
    for name in ("data_validation", "training"):
        shutil.copytree(pipeline_config.paths.reports_dir / name, reports / name)
    paths = pipeline_config.paths.model_copy(
        update={"reports_dir": reports, "prediction_log_dir": tmp_path / "predictions"}
    )
    return pipeline_config.model_copy(update={"paths": paths})


@pytest.fixture(scope="module")
def splits(pipeline_config):
    """(raw data, training rows, test rows) of the pipeline."""
    metadata = json.loads(processed_paths(pipeline_config).metadata.read_text(encoding="utf-8"))
    raw = pd.read_csv(pipeline_config.raw_data_path)
    return raw, metadata["split"]["train_source_rows"], metadata["split"]["test_source_rows"]


def serve(config, frame, *, request_id="r1", now=None):
    """Log ``frame`` the way the API does: the pipeline model's predictions and probabilities."""
    model = load_model(training_paths(config).model)
    rows = frame[FEATURES].to_dict(orient="records")
    labels = [int(label) for label in model.predict(frame[FEATURES])]
    probabilities = [
        {str(label): round(float(p), 6) for label, p in zip(model.classes_, row, strict=True)}
        for row in model.predict_proba(frame[FEATURES])
    ]
    writer = PredictionLogWriter(config.paths.prediction_log_dir)
    log_rows(writer, rows, labels, probabilities, now=now or datetime.now(timezone.utc), request_id=request_id)


def test_reference_is_the_training_split_with_the_models_predictions(config, splits):
    raw, train_rows, _ = splits
    reference = monitoring.build_reference(config)

    assert len(reference.frame) == len(train_rows) == 142
    assert reference.features == FEATURES and reference.classes == [0, 1, 2]
    np.testing.assert_array_equal(reference.frame[FEATURES], raw.iloc[train_rows][FEATURES])
    assert reference.frame["confidence"].between(1 / 3, 1).all()
    assert (reference.frame["prediction"] == raw.iloc[train_rows]["target"].to_numpy()).mean() > 0.95


def test_fresh_data_from_the_training_distribution_is_ok(config, splits):
    raw, _, test_rows = splits
    serve(config, raw.iloc[test_rows])

    result = monitoring.run_monitoring(config)

    assert (result.status, result.exit_code, result.alerts) == ("ok", 0, [])
    files = {path.name for path in result.run_dir.iterdir()}
    assert files == {"data_quality.html", "data_drift.html", "prediction_drift.html", "summary.json", "summary.md"}
    for name in ("data_quality.html", "data_drift.html", "prediction_drift.html"):
        assert (result.run_dir / name).read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")

    summary = json.loads((result.run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["current"]["prediction_source"] == "input"
    assert summary["current"]["model_versions"] == {"5": 36}
    assert summary["data_quality"]["invalid_rows"] == 0 and summary["data_quality"]["rows_read"] == 36
    assert summary["data_drift"]["drifted_columns"] == [] and len(summary["data_drift"]["columns"]) == 13
    assert summary["prediction_drift"]["prediction_drift"] is False
    assert summary["prediction_drift"]["class_drift"]["method"] == "chi-square p_value"

    base = monitoring.monitoring_dir(config)
    assert json.loads((base / "latest.json").read_text(encoding="utf-8"))["run_id"] == result.run_dir.name
    [history] = (base / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(history)["status"] == "ok"
    assert "# Monitoring run" in (result.run_dir / "summary.md").read_text(encoding="utf-8")
    for path in (result.run_dir / "summary.json", result.run_dir / "summary.md", base / "latest.json", base / "history.jsonl"):
        assert b"\r" not in path.read_bytes(), f"{path.name} must use LF line endings on every OS"


def test_shifted_features_raise_a_data_drift_alert(config, splits, tmp_path):
    raw, _, test_rows = splits
    shifted = raw.iloc[test_rows][FEATURES].copy()
    for name in ("alcohol", "malic_acid", "magnesium", "color_intensity", "proline", "hue", "flavanoids"):
        shifted[name] = shifted[name] * 1.6
    shifted.to_csv(tmp_path / "shifted.csv", index=False)

    result = monitoring.run_monitoring(config, current_path=tmp_path / "shifted.csv")

    assert result.status == "alert" and result.exit_code == 1
    assert "data_drift" in result.alerts
    drift = result.summary["data_drift"]
    assert drift["dataset_drift"] and {"alcohol", "proline", "magnesium"} <= set(drift["drifted_columns"])
    # no prediction column: scored with the reference model
    assert result.summary["current"]["prediction_source"].startswith("computed")


def test_a_changed_class_mix_raises_a_prediction_drift_alert(config, splits):
    raw, _, _ = splits
    serve(config, raw[raw["target"] == 0].head(45))  # only class 0 wines

    result = monitoring.run_monitoring(config)

    assert "prediction_drift" in result.alerts
    prediction = result.summary["prediction_drift"]
    assert prediction["class_drift"]["drift_detected"]
    assert prediction["class_share"]["current"]["0"] > 0.9


def test_invalid_rows_raise_a_data_quality_alert_and_are_exported(config, splits, tmp_path):
    raw, _, test_rows = splits
    batch = raw.iloc[test_rows][FEATURES].reset_index(drop=True).astype(object)
    batch.loc[0, "alcohol"] = "twelve"  # ("n/a", "NA" ... are read as missing by pandas)
    batch.loc[1, "ash"] = -2.0
    batch.loc[2, "proline"] = None
    batch.to_csv(tmp_path / "batch.csv", index=False)

    result = monitoring.run_monitoring(config, current_path=tmp_path / "batch.csv")

    assert result.alerts == ["data_quality"] and result.exit_code == 1
    quality = result.summary["data_quality"]
    assert quality["invalid_rows"] == 3 and quality["valid_feature_rows"] == 33
    assert quality["problems_by_column"] == {
        "alcohol": {"non_numeric": 1}, "ash": {"below_min": 1}, "proline": {"missing": 1}
    }
    assert b"\r" not in (result.run_dir / "invalid_rows.csv").read_bytes()  # LF on every OS
    invalid = pd.read_csv(result.run_dir / "invalid_rows.csv")
    assert list(invalid["problems"]) == ["alcohol: non_numeric", "ash: below_min", "proline: missing"]
    assert "data_drift.html" in result.summary["reports"].values()  # drift still judged on the 33 valid rows


def test_unreadable_log_records_count_as_bad_data(config, splits):
    raw, _, test_rows = splits
    serve(config, raw.iloc[test_rows], now=NOW)
    log_file = config.paths.prediction_log_dir / log_file_name(NOW)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("garbage\n" * 4)

    result = monitoring.run_monitoring(config, days=None, now=NOW)

    assert "data_quality" in result.alerts
    assert result.summary["data_quality"]["unreadable_records"] == 4


def test_no_data_is_reported_with_exit_code_2(config):
    result = monitoring.run_monitoring(config)

    assert (result.status, result.exit_code) == ("no_data", 2)
    assert {path.name for path in result.run_dir.iterdir()} == {"summary.json", "summary.md"}


def test_too_few_rows_skip_the_drift_tests(config, splits):
    raw, _, test_rows = splits
    serve(config, raw.iloc[test_rows[:10]])

    result = monitoring.run_monitoring(config)

    assert (result.status, result.exit_code) == ("insufficient_data", 2)
    assert "skipped" in result.summary["data_drift"] and "skipped" in result.summary["prediction_drift"]
    assert result.summary["reports"] == {"data_quality": "data_quality.html"}


def test_records_outside_the_window_are_ignored(config, splits):
    raw, _, test_rows = splits
    serve(config, raw.iloc[test_rows], now=NOW - timedelta(days=30))

    assert monitoring.run_monitoring(config, days=7, now=NOW).status == "no_data"
    assert monitoring.run_monitoring(config, days=60, now=NOW).status == "ok"


def test_a_missing_model_is_an_error(config, tmp_path):
    paths = config.paths.model_copy(update={"models_dir": tmp_path / "no-models"})
    with pytest.raises(monitoring.ReferenceDataError, match="Model not found"):
        monitoring.run_monitoring(config.model_copy(update={"paths": paths}))


def test_changed_raw_data_is_an_error(config, tmp_path):
    raw_dir = tmp_path / "raw"
    shutil.copytree(config.paths.raw_data_dir, raw_dir)
    copied = config.model_copy(update={"paths": config.paths.model_copy(update={"raw_data_dir": raw_dir})})
    assert len(monitoring.build_reference(copied).frame) == 142  # an identical copy is fine

    with copied.raw_data_path.open("a", encoding="utf-8") as handle:
        handle.write("1,2,3\n")
    with pytest.raises(monitoring.ReferenceDataError, match="changed since it was validated"):
        monitoring.build_reference(copied)


def test_old_report_folders_are_pruned(tmp_path):
    for name in ("20261201T000000Z", "20261202T000000Z", "20261202T000000Z-2", "20261203T000000Z", "keep-me"):
        (tmp_path / name).mkdir()
    removed = monitoring.prune_runs(tmp_path, keep=2)

    assert [path.name for path in removed] == ["20261201T000000Z", "20261202T000000Z"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["20261202T000000Z-2", "20261203T000000Z", "keep-me"]


def test_command_line_exit_codes(config, splits, tmp_path, monkeypatch):
    raw, _, test_rows = splits
    monkeypatch.setattr(monitoring, "load_stage_config", lambda path, log_file: config)
    raw.iloc[test_rows][FEATURES].to_csv(tmp_path / "fresh.csv", index=False)

    assert monitoring.main(["--current", str(tmp_path / "fresh.csv")]) == 0
    assert monitoring.main([]) == 2  # empty prediction log
    assert monitoring.main(["--days", "0"]) == 2
    assert monitoring.main(["--current", str(tmp_path / "missing.csv")]) == 2
    latest = json.loads((monitoring.monitoring_dir(config) / "latest.json").read_text(encoding="utf-8"))
    assert latest["status"] == "error" and "not found" in latest["messages"][0]
