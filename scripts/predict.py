"""Predict with a registered model, by default the 'champion' (the tracking server must be running).

Usage (from the project root):
    python scripts/predict.py --input data/raw/wine.csv
    python scripts/predict.py --input samples.csv --output predictions.csv [--version N | --alias candidate]

Exit codes: 0 = success, 1 = input missing or lacks feature columns, 2 = configuration error,
3 = no such model version/alias, or the tracking server is unreachable.
"""

import sys

from mlops_core.pipelines.prediction import main

if __name__ == "__main__":
    sys.exit(main())
