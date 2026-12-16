import numpy as np
import pandas as pd
import pytest

from mlops_core.data.schema import SchemaError, load_schema
from mlops_core.data.validation import validate_against_schema


def check(report, name):
    return next(result for result in report.checks if result.name == name)


# ---------------------------------------------------------------- schema loading


def test_project_schema_describes_wine(wine_schema):
    assert wine_schema.dataset == "wine"
    assert wine_schema.target == "target"
    assert len(wine_schema.columns) == 14


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("dataset: [unclosed", "not valid YAML"),
        ("dataset: x\ntarget: y\ncolumns: {y: {dtype: text}}", "Invalid schema"),
        ("dataset: x\ntarget: missing\ncolumns: {y: {dtype: float}}", "target column 'missing'"),
        ("dataset: x\ntarget: y\ncolumns: {y: {dtype: float, min: 5, max: 1}}", "greater than max"),
        ("dataset: x\ntarget: y\nunknown_key: 1\ncolumns: {y: {dtype: float}}", "Invalid schema"),
    ],
)
def test_malformed_schema_is_rejected(tmp_path, content, message):
    path = tmp_path / "schema.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(SchemaError, match=message):
        load_schema(path)


def test_missing_schema_file_is_rejected(tmp_path):
    with pytest.raises(SchemaError, match="not found"):
        load_schema(tmp_path / "missing.yaml")


# ---------------------------------------------------------------- validation checks


def test_clean_wine_data_passes(wine_frame, wine_schema):
    report = validate_against_schema(wine_frame, wine_schema)
    assert report.passed
    assert report.status == "passed"
    assert [result.status for result in report.checks] == ["passed"] * 6
    assert (report.n_rows, report.n_columns) == (178, 14)


def test_missing_values_fail(wine_frame, wine_schema):
    wine_frame.loc[[0, 5], "alcohol"] = np.nan
    report = validate_against_schema(wine_frame, wine_schema)
    result = check(report, "missing_values")
    assert result.status == "failed"
    assert result.details["missing_by_column"] == {"alcohol": 2}
    assert not report.passed


def test_duplicate_rows_fail(wine_frame, wine_schema):
    frame = pd.concat([wine_frame, wine_frame.iloc[[10]]], ignore_index=True)
    result = check(validate_against_schema(frame, wine_schema), "duplicates")
    assert result.status == "failed"
    assert result.details["duplicate_rows"] == 1
    assert result.details["example_rows"] == [178]


def test_duplicates_only_warn_when_schema_allows_them(wine_frame, wine_schema):
    schema = wine_schema.model_copy(update={"allow_duplicates": True})
    frame = pd.concat([wine_frame, wine_frame.iloc[[10]]], ignore_index=True)
    report = validate_against_schema(frame, schema)
    assert check(report, "duplicates").status == "warning"
    assert report.passed
    assert report.status == "warning"


def test_wrong_data_type_fails(wine_frame, wine_schema):
    wine_frame["magnesium"] = wine_frame["magnesium"].astype(str)
    wine_frame.loc[7, "magnesium"] = "abc"
    report = validate_against_schema(wine_frame, wine_schema)

    types = check(report, "data_types")
    assert types.status == "failed"
    assert types.details["mismatches"]["magnesium"] == {"expected": "float", "actual": "object"}

    invalid = check(report, "invalid_values")
    assert invalid.details["issues"]["magnesium"]["non_numeric"] == 1
    assert invalid.details["issues"]["magnesium"]["example_rows"] == [7]


def test_float_target_fails_integer_type_check(wine_frame, wine_schema):
    wine_frame["target"] = wine_frame["target"].astype(float)
    result = check(validate_against_schema(wine_frame, wine_schema), "data_types")
    assert result.status == "failed"
    assert "target" in result.details["mismatches"]


@pytest.mark.parametrize(
    ("column", "value", "kind"),
    [
        ("malic_acid", -1.0, "below_min"),
        ("alcohol", 150.0, "above_max"),
        ("target", 5, "not_allowed"),
        ("proline", np.inf, "non_finite"),
    ],
)
def test_invalid_values_fail(wine_frame, wine_schema, column, value, kind):
    wine_frame.loc[3, column] = value
    result = check(validate_against_schema(wine_frame, wine_schema), "invalid_values")
    assert result.status == "failed"
    assert result.details["issues"][column][kind] == 1
    assert result.details["issues"][column]["example_rows"] == [3]


def test_missing_column_fails(wine_frame, wine_schema):
    result = check(validate_against_schema(wine_frame.drop(columns=["hue"]), wine_schema), "columns")
    assert result.status == "failed"
    assert result.details["missing"] == ["hue"]


def test_unexpected_column_warns(wine_frame, wine_schema):
    wine_frame["batch_id"] = 1
    report = validate_against_schema(wine_frame, wine_schema)
    assert check(report, "columns").status == "warning"
    assert report.passed


def test_too_few_rows_fail(wine_frame, wine_schema):
    result = check(validate_against_schema(wine_frame.head(10), wine_schema), "row_count")
    assert result.status == "failed"
