"""Run the training stage (requires ingestion and preprocessing first).

Usage (from the project root):
    python scripts/run_training.py
    python scripts/run_training.py --config configs/config.yaml

Exit codes: 0 = success, 1 = processed data missing/changed/leaking, 2 = configuration or training error.
"""

import sys

from mlops_core.pipelines.training import main

if __name__ == "__main__":
    sys.exit(main())
