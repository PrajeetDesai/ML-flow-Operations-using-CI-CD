import json
import logging
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from mlops_core.config import PROJECT_ROOT
from mlops_core.data import ingestion
from mlops_core.data.ingestion import DatasetSource, fetch_wine_dataset
from mlops_core.data.io import load_dataset
from mlops_core.data.schema import SchemaError
from mlops_core.data.validation import DataValidationError
from mlops_core.pipelines.data_ingestion import run_data_ingestion


def test_pipeline_ingests_validates_and_reports(tmp_config, caplog):
    with caplog.at_level(logging.INFO):
        output = run_data_ingestion(tmp_config)

    assert output.validation.passed
    assert output.ingestion.path == tmp_config.raw_data_path
    pd.testing.assert_frame_equal(load_dataset(tmp_config.raw_data_path), fetch_wine_dataset())

    report = json.loads(output.reports.json.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["metadata"]["sha256"] == output.ingestion.sha256
    assert output.reports.markdown.is_file()

    assert "Data ingestion started" in caplog.text
    assert "Check invalid_values" in caplog.text
    assert "Data ingestion finished" in caplog.text


def test_pipeline_writes_report_then_raises_on_bad_data(tmp_config, monkeypatch):
    def corrupted_wine():
        frame = fetch_wine_dataset()
        frame.loc[0, "alcohol"] = -5.0
        return frame

    monkeypatch.setitem(ingestion.DATASET_SOURCES, "wine", DatasetSource(corrupted_wine, "corrupted test data"))

    with pytest.raises(DataValidationError, match="invalid_values") as exc_info:
        run_data_ingestion(tmp_config)

    assert exc_info.value.report is not None
    assert not exc_info.value.report.passed
    report_file = tmp_config.paths.reports_dir / "data_validation" / "wine_validation_report.json"
    assert json.loads(report_file.read_text(encoding="utf-8"))["status"] == "failed"


def test_pipeline_stops_before_writing_when_schema_is_missing(tmp_config, tmp_path):
    data = tmp_config.data.model_copy(update={"schema_file": tmp_path / "missing.yaml"})
    config = tmp_config.model_copy(update={"data": data})

    with pytest.raises(SchemaError, match="not found"):
        run_data_ingestion(config)
    assert not config.raw_data_path.exists()


def test_pipeline_rejects_schema_for_another_dataset(tmp_config):
    config = tmp_config.model_copy(update={"data": tmp_config.data.model_copy(update={"dataset_name": "iris"})})
    with pytest.raises(SchemaError, match="'wine'.*'iris'"):
        run_data_ingestion(config)


# ---------------------------------------------------------------- command line


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/run_ingestion.py", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_cli_success(tmp_config, tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(tmp_config.model_dump(mode="json")), encoding="utf-8")

    result = run_cli("--config", str(config_file))

    assert result.returncode == 0, result.stderr
    assert tmp_config.raw_data_path.is_file()
    log_text = (tmp_config.paths.logs_dir / "ingestion.log").read_text(encoding="utf-8")
    assert "Data ingestion finished" in log_text


def test_cli_reports_configuration_errors(tmp_path):
    result = run_cli("--config", str(tmp_path / "missing.yaml"))
    assert result.returncode == 2
    assert "Configuration error" in result.stderr
