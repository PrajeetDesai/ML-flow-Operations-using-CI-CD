from pathlib import Path

import pandas as pd
import pytest

from mlops_core.data import ingestion
from mlops_core.data.ingestion import (
    DataIngestionError,
    fetch_dataset,
    fetch_wine_dataset,
    ingest_dataset,
    standardize_column_names,
)


def test_standardize_column_names():
    assert standardize_column_names(["od280/od315_of_diluted_wines", "Malic Acid", "hue"]) == [
        "od280_od315_of_diluted_wines",
        "malic_acid",
        "hue",
    ]


def test_standardize_column_names_rejects_collisions():
    with pytest.raises(DataIngestionError, match="not unique"):
        standardize_column_names(["Malic Acid", "malic_acid"])


def test_fetch_wine_dataset():
    frame = fetch_wine_dataset()
    assert frame.shape == (178, 14)
    assert "od280_od315_of_diluted_wines" in frame.columns
    assert set(frame["target"].unique()) == {0, 1, 2}


def test_unknown_dataset_is_rejected():
    with pytest.raises(DataIngestionError, match="Unknown dataset 'iris'"):
        fetch_dataset("iris")


def test_loader_failure_is_wrapped(monkeypatch):
    def broken_loader(**_kwargs):
        raise OSError("data file missing")

    monkeypatch.setattr(ingestion, "load_wine", broken_loader)
    with pytest.raises(DataIngestionError, match="Wine dataset") as exc_info:
        fetch_wine_dataset()
    assert isinstance(exc_info.value.__cause__, OSError)


def test_ingest_writes_csv_and_detects_reruns(tmp_path):
    output = tmp_path / "raw" / "wine.csv"

    first = ingest_dataset("wine", output)
    assert output.is_file()
    assert (first.n_rows, first.n_columns) == (178, 14)
    assert len(first.sha256) == 64
    assert first.size_bytes == output.stat().st_size
    assert first.changed

    second = ingest_dataset("wine", output)
    assert second.sha256 == first.sha256
    assert not second.changed
    assert not list(output.parent.glob("*.tmp"))


def test_failed_write_leaves_previous_file_intact(tmp_path, monkeypatch):
    output = tmp_path / "wine.csv"
    output.write_text("previous,content\n1,2\n", encoding="utf-8")

    def failing_to_csv(self, path, *args, **kwargs):
        Path(path).write_text("partial", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", failing_to_csv)
    with pytest.raises(DataIngestionError, match="disk full"):
        ingest_dataset("wine", output)

    assert output.read_text(encoding="utf-8") == "previous,content\n1,2\n"
    assert not list(tmp_path.glob("*.tmp"))
