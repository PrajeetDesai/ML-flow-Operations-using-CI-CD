"""Batch inference with a registered model (by default the 'champion').

Run from the project root (the MLflow tracking server must be running):
    python scripts/predict.py --input data/raw/wine.csv
    python scripts/predict.py --input new_samples.csv --output predictions.csv
    python scripts/predict.py --input new_samples.csv --version 3

The input needs the model's raw feature columns; other columns (for example the target) are kept in
the output but not used. The output adds ``prediction`` and ``model_version`` columns.

Exit codes: 0 = success, 1 = input file missing or lacks feature columns, 2 = configuration error,
3 = no such model version/alias, or the tracking server is unreachable.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from mlops_core.data.io import load_dataset, save_dataset
from mlops_core.pipelines.common import load_stage_config, parse_stage_args
from mlops_core.tracking.errors import TrackingError
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path

if TYPE_CHECKING:
    from mlops_core.tracking.model_registry import LoadedModel

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_INPUT_ERROR = 1
EXIT_ERROR = 2
EXIT_TRACKING_ERROR = 3


class PredictionInputError(ValueError):
    """The input data cannot be scored by the model."""


def predict_frame(loaded: LoadedModel, frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` plus the model's ``prediction`` and the ``model_version`` that made it."""
    features = list(loaded.model.feature_names_in_)
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise PredictionInputError(f"Input lacks the model's feature column(s): {missing}")
    result = frame.copy()
    result["prediction"] = loaded.model.predict(frame[features])
    result["model_version"] = loaded.version
    return result


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, required=True, help="CSV or Parquet file with raw feature columns")
    parser.add_argument("--output", type=Path, help="where to write the predictions (default: artifacts/predictions/)")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--alias", default="champion", help="registry alias to load (default: champion)")
    choice.add_argument("--version", help="registered version to load instead of an alias")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_stage_args("Predict with a registered model (default: the champion).", argv, _add_arguments)
    config = load_stage_config(args.config, "prediction.log")
    if config is None:
        return EXIT_ERROR
    output = args.output or config.paths.artifacts_dir / "predictions" / f"{args.input.stem}_predictions.csv"

    from mlops_core.tracking.model_registry import ModelRegistry  # MLflow is slow to import

    started = time.perf_counter()
    try:
        frame = load_dataset(args.input)
        loaded = ModelRegistry.connect(config.mlflow).load(alias=args.alias, version=args.version)
        result = predict_frame(loaded, frame)
        save_dataset(result, output)
    except (OSError, ValueError) as exc:  # includes PredictionInputError and unreadable files
        logger.error("Prediction failed: %s", exc)
        return EXIT_INPUT_ERROR
    except TrackingError as exc:
        logger.error("%s", exc)
        return EXIT_TRACKING_ERROR

    counts = result["prediction"].value_counts().sort_index().to_dict()
    logger.info(
        "Predicted %d rows with %s (%s) in %.2fs: classes %s -> %s",
        len(result), loaded.uri, f"alias '{loaded.alias}'" if loaded.alias else "pinned version",
        time.perf_counter() - started, counts, display_path(output),
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
