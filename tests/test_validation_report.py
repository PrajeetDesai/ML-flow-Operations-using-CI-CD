import json

import numpy as np

from mlops_core.data.report import build_report, write_validation_report
from mlops_core.data.validation import validate_against_schema


def test_report_files_for_clean_data(tmp_path, wine_frame, wine_schema):
    validation = validate_against_schema(wine_frame, wine_schema)
    report = build_report(validation, wine_frame, target="target", metadata={"source": "test"})
    paths = write_validation_report(report, tmp_path / "reports", "wine_validation_report")

    data = json.loads(paths.json.read_text(encoding="utf-8"))
    assert data["status"] == "passed"
    assert data["passed"] is True
    assert len(data["checks"]) == 6
    assert data["target_distribution"] == {"0": 59, "1": 71, "2": 48}
    assert len(data["column_profile"]) == 14
    assert data["metadata"] == {"source": "test"}

    markdown = paths.markdown.read_text(encoding="utf-8")
    assert markdown.startswith("# Data Validation Report: wine")
    assert "**Status:** PASSED" in markdown
    assert "Issue details" not in markdown


def test_report_lists_issue_details_for_failures(tmp_path, wine_frame, wine_schema):
    wine_frame.loc[0, "malic_acid"] = -2.0
    validation = validate_against_schema(wine_frame, wine_schema)
    report = build_report(validation, wine_frame, target="target", metadata={})
    paths = write_validation_report(report, tmp_path, "report")

    markdown = paths.markdown.read_text(encoding="utf-8")
    assert "**Status:** FAILED" in markdown
    assert "### invalid_values (FAILED)" in markdown
    assert json.loads(paths.json.read_text(encoding="utf-8"))["passed"] is False


def test_report_json_stays_valid_with_nan_statistics(tmp_path, wine_frame, wine_schema):
    single_row = wine_frame.head(1).copy()
    single_row["empty"] = np.nan  # all-missing column and std of one row are both NaN
    validation = validate_against_schema(single_row, wine_schema)
    report = build_report(validation, single_row, target="target", metadata={})
    paths = write_validation_report(report, tmp_path, "report")  # allow_nan=False would raise on NaN

    profile = {col["column"]: col for col in json.loads(paths.json.read_text(encoding="utf-8"))["column_profile"]}
    assert profile["alcohol"]["std"] is None
    assert "min" not in profile["empty"]
