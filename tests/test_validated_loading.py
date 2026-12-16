import json

import pytest

from mlops_core.data import DataValidationError, load_validated_dataset


def test_loads_data_with_passed_matching_report(ingested_config):
    frame = load_validated_dataset(ingested_config.raw_data_path, ingested_config.validation_report_path)
    assert frame.shape == (178, 14)


def test_missing_data_file(tmp_config):
    with pytest.raises(FileNotFoundError):
        load_validated_dataset(tmp_config.raw_data_path, tmp_config.validation_report_path)


def test_missing_report(ingested_config):
    ingested_config.validation_report_path.unlink()
    with pytest.raises(DataValidationError, match="No validation report"):
        load_validated_dataset(ingested_config.raw_data_path, ingested_config.validation_report_path)


def test_unreadable_report(ingested_config):
    ingested_config.validation_report_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataValidationError, match="Could not read"):
        load_validated_dataset(ingested_config.raw_data_path, ingested_config.validation_report_path)


def test_failed_report(ingested_config):
    path = ingested_config.validation_report_path
    report = json.loads(path.read_text(encoding="utf-8"))
    report.update(passed=False, status="failed")
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(DataValidationError, match="did not pass validation"):
        load_validated_dataset(ingested_config.raw_data_path, path)


def test_data_changed_after_validation(ingested_config):
    with ingested_config.raw_data_path.open("a", encoding="utf-8") as handle:
        handle.write("13.0,2.0,2.4,19.0,100.0,2.3,2.0,0.4,1.6,5.0,1.0,2.6,750.0,1\n")
    with pytest.raises(DataValidationError, match="changed since it was validated"):
        load_validated_dataset(ingested_config.raw_data_path, ingested_config.validation_report_path)
