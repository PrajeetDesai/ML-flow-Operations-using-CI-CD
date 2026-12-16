"""Pipeline files are byte-identical on Windows and Linux: UTF-8 text with LF line endings.

DVC versions data by the hash of its bytes. CSV and JSON files written with the operating system's
line ending (CRLF on Windows) would give the same data a different version on each platform.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
from conftest import redirect_outputs, with_fast_models

from mlops_core.config import AppConfig
from mlops_core.data.io import CSV_WRITE_OPTIONS, load_dataset, save_dataset

# Columns deliberately not in alphabetical order; values that are easy to get wrong in a CSV.
SAMPLE = pd.DataFrame(
    {
        "zeta": [0.1, 1e-10, -123456789.12345679, None],
        "alpha": [1, 2, 3, 4],
        "name": ["café", 'say "hi"', "comma, inside", "two\nlines"],
    }
)


def test_csv_bytes_do_not_depend_on_the_operating_system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    written: dict[str, bytes] = {}
    for name, line_separator in (("windows", "\r\n"), ("linux", "\n")):
        monkeypatch.setattr(os, "linesep", line_separator)
        written[name] = save_dataset(SAMPLE, tmp_path / f"{name}.csv").read_bytes()

    assert written["windows"] == written["linux"]
    assert b"\r" not in written["windows"]

    # Without the explicit options pandas follows os.linesep: what the pipeline used to do on Windows.
    monkeypatch.setattr(os, "linesep", "\r\n")
    SAMPLE.to_csv(tmp_path / "pandas_default.csv", index=False)
    assert b"\r\n" in (tmp_path / "pandas_default.csv").read_bytes()


def test_csv_is_utf8_with_the_header_in_column_order_and_no_index(tmp_path: Path):
    data = save_dataset(SAMPLE, tmp_path / "sample.csv").read_bytes()

    text = data.decode("utf-8")  # raises if the file is not UTF-8
    assert text.splitlines()[0] == "zeta,alpha,name"
    assert "café".encode("utf-8") in data
    assert CSV_WRITE_OPTIONS == {"encoding": "utf-8", "lineterminator": "\n"}


def test_values_survive_a_round_trip_exactly(tmp_path: Path):
    path = save_dataset(SAMPLE, tmp_path / "sample.csv")

    pd.testing.assert_frame_equal(load_dataset(path), SAMPLE, check_exact=True)
    # pandas' default parser does not guarantee this; load_dataset uses the exact one.
    assert pd.read_csv(path)["zeta"][2] != SAMPLE["zeta"][2]


def test_the_wine_data_round_trips_unchanged(wine_frame: pd.DataFrame, tmp_path: Path):
    path = save_dataset(wine_frame, tmp_path / "wine.csv")

    assert b"\r" not in path.read_bytes()
    pd.testing.assert_frame_equal(load_dataset(path), wine_frame, check_exact=True)


def test_callers_can_still_pass_their_own_csv_options(tmp_path: Path):
    path = save_dataset(SAMPLE.head(2), tmp_path / "semicolon.csv", sep=";")

    assert path.read_bytes().startswith(b"zeta;alpha;name\n")


@pytest.fixture(scope="module")
def pipeline_outputs(project_config: AppConfig, tmp_path_factory: pytest.TempPathFactory) -> AppConfig:
    """Ingestion, preprocessing and training outputs in a private folder (no MLflow)."""
    from mlops_core.pipelines.data_ingestion import run_data_ingestion
    from mlops_core.pipelines.preprocessing import run_preprocessing
    from mlops_core.pipelines.training import run_training

    config = with_fast_models(redirect_outputs(project_config, tmp_path_factory.mktemp("outputs")))
    run_data_ingestion(config)
    run_preprocessing(config)
    run_training(config)
    return config


def test_every_text_file_the_pipeline_writes_uses_lf(pipeline_outputs: AppConfig):
    folders = (
        pipeline_outputs.paths.raw_data_dir,
        pipeline_outputs.paths.processed_data_dir,
        pipeline_outputs.paths.reports_dir,
    )
    files = [path for folder in folders for path in folder.rglob("*") if path.suffix in {".csv", ".json", ".md"}]

    names = {path.name for path in files}
    assert {"wine.csv", "train.csv", "test.csv", "preprocessing_config.json", "metrics.json", "scores.json",
            "model_comparison.md", "mlflow_run.json"} <= names
    assert any(name.endswith("_validation_report.json") for name in names)
    crlf = [str(path) for path in files if b"\r" in path.read_bytes()]
    assert crlf == [], f"files with CR line endings: {crlf}"
