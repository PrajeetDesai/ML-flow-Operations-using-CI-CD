"""Dataset ingestion: fetch a source dataset and store it unchanged (apart from column names) as raw CSV."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.datasets import load_wine

from mlops_core.data.io import file_sha256, save_dataset
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestionError(RuntimeError):
    """Raised when a dataset cannot be fetched or stored."""


def standardize_column_names(columns: Iterable[object]) -> list[str]:
    """Lower-case snake_case names: 'od280/od315_of_diluted_wines' -> 'od280_od315_of_diluted_wines'."""
    names = [re.sub(r"[^0-9a-zA-Z]+", "_", str(column)).strip("_").lower() for column in columns]
    if "" in names or len(set(names)) != len(names):
        raise DataIngestionError(f"Column names are empty or not unique after standardization: {names}")
    return names


def fetch_wine_dataset() -> pd.DataFrame:
    """Load the scikit-learn Wine dataset (bundled with scikit-learn; no download needed)."""
    try:
        bunch = load_wine(as_frame=True)
    except (OSError, ValueError) as exc:
        raise DataIngestionError("Could not load the scikit-learn Wine dataset") from exc

    frame = bunch.frame.copy()
    frame.columns = standardize_column_names(frame.columns)
    return frame


@dataclass(frozen=True)
class DatasetSource:
    loader: Callable[[], pd.DataFrame]
    description: str


# Registry of supported datasets; add new sources here.
DATASET_SOURCES: dict[str, DatasetSource] = {
    "wine": DatasetSource(
        loader=fetch_wine_dataset,
        description=f"sklearn.datasets.load_wine (scikit-learn {sklearn.__version__}), UCI Wine recognition data",
    ),
}


def fetch_dataset(name: str) -> pd.DataFrame:
    source = DATASET_SOURCES.get(name)
    if source is None:
        raise DataIngestionError(f"Unknown dataset '{name}'. Available: {sorted(DATASET_SOURCES)}")

    frame = source.loader()
    if frame.empty:
        raise DataIngestionError(f"Dataset '{name}' returned no rows")
    return frame


@dataclass(frozen=True)
class IngestionResult:
    dataset: str
    source: str
    path: Path
    n_rows: int
    n_columns: int
    size_bytes: int
    sha256: str
    changed: bool  # False when an identical file was already in place


def ingest_dataset(name: str, output_path: str | Path) -> IngestionResult:
    """Fetch dataset ``name`` and write it as CSV to ``output_path``.

    Raises:
        DataIngestionError: The dataset is unknown, cannot be loaded, or cannot be written.
    """
    output_path = Path(output_path)
    frame = fetch_dataset(name)
    logger.info("Fetched dataset '%s': %d rows x %d columns", name, *frame.shape)

    try:
        previous_sha256 = file_sha256(output_path) if output_path.is_file() else None
        save_dataset(frame, output_path)
        sha256 = file_sha256(output_path)
        size_bytes = output_path.stat().st_size
    except (OSError, ValueError) as exc:
        raise DataIngestionError(f"Could not write raw dataset to {output_path}: {exc}") from exc

    changed = previous_sha256 != sha256
    if previous_sha256 is None:
        logger.info("Created raw data file %s (%d bytes)", output_path, size_bytes)
    elif changed:
        logger.warning("Raw data file %s was replaced with different content", output_path)
    else:
        logger.info("Raw data file %s unchanged (same checksum)", output_path)

    return IngestionResult(
        dataset=name,
        source=DATASET_SOURCES[name].description,
        path=output_path,
        n_rows=frame.shape[0],
        n_columns=frame.shape[1],
        size_bytes=size_bytes,
        sha256=sha256,
        changed=changed,
    )
