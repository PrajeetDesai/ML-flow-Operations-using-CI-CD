"""Read and write tabular datasets (CSV or Parquet, chosen by file extension)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = (".csv", ".parquet")

# CSV files are byte-identical on every operating system: UTF-8, LF line endings (pandas would use
# os.linesep, CRLF on Windows), no index column, columns in the frame's order. DVC hashes the bytes,
# so a Windows and a Linux run of the pipeline record the same data version.
CSV_WRITE_OPTIONS: dict[str, Any] = {"encoding": "utf-8", "lineterminator": "\n"}
# pandas' default fast float parser can be off by one unit in the last place (it reads
# -123456789.12345679 as -123456789.1234568); "round_trip" reads back exactly what was written.
CSV_READ_OPTIONS: dict[str, Any] = {"encoding": "utf-8", "float_precision": "round_trip"}
# Text outputs (JSON, Markdown) are written with LF line endings for the same reason.
TEXT_NEWLINE = "\n"


def file_sha256(path: str | Path) -> str:
    """SHA-256 checksum of a file, used to tie reports and outputs to exact input data."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{path.suffix}' for {path}. Supported: {', '.join(SUPPORTED_SUFFIXES)}"
        )
    return suffix


def load_dataset(path: str | Path, **read_kwargs: Any) -> pd.DataFrame:
    """Load a dataset; extra keyword arguments go to the pandas reader."""
    path = Path(path)
    suffix = _check_suffix(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if suffix == ".csv":
        frame = pd.read_csv(path, **{**CSV_READ_OPTIONS, **read_kwargs})
    else:
        frame = pd.read_parquet(path, **read_kwargs)
    logger.info("Loaded %d rows x %d columns from %s", *frame.shape, path)
    return frame


def save_dataset(frame: pd.DataFrame, path: str | Path, **write_kwargs: Any) -> Path:
    """Save a dataset without the index, creating parent folders as needed.

    CSV files use :data:`CSV_WRITE_OPTIONS` (UTF-8, LF line endings), so the same data gives the
    same bytes on Windows and Linux. The data is written to a temporary file first and then moved
    into place, so a failed write never leaves a partial file at ``path``.
    """
    path = Path(path)
    suffix = _check_suffix(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")

    try:
        if suffix == ".csv":
            frame.to_csv(temp_path, index=False, **{**CSV_WRITE_OPTIONS, **write_kwargs})
        else:
            frame.to_parquet(temp_path, index=False, **write_kwargs)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info("Saved %d rows x %d columns to %s", *frame.shape, path)
    return path
