import numpy as np
import pandas as pd
import pytest

from mlops_core.data import DataValidationError, load_dataset, save_dataset, validate_dataframe


def _nan_for_missing_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Parquet reads missing text values back as None; use NaN like the original frame."""
    frame = frame.copy()
    for column in frame.select_dtypes(include="object"):
        frame[column] = frame[column].where(frame[column].notna(), np.nan)
    return frame


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_save_and_load_round_trip(tmp_path, sample_frame, suffix):
    path = save_dataset(sample_frame, tmp_path / "nested" / f"data{suffix}")
    loaded = _nan_for_missing_text(load_dataset(path))
    pd.testing.assert_frame_equal(loaded, sample_frame, check_dtype=False)


def test_unsupported_extension_is_rejected(tmp_path, sample_frame):
    with pytest.raises(ValueError, match="Unsupported file type"):
        save_dataset(sample_frame, tmp_path / "data.xlsx")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_validate_dataframe_reports_missing_columns(sample_frame):
    with pytest.raises(DataValidationError, match="price"):
        validate_dataframe(sample_frame, ["age", "price"])


def test_validate_dataframe_rejects_empty_frame():
    with pytest.raises(DataValidationError, match="empty"):
        validate_dataframe(pd.DataFrame())
