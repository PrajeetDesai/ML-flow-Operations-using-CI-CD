"""Run the preprocessing stage (requires a successful ingestion run first).

Usage (from the project root):
    python scripts/run_preprocessing.py
    python scripts/run_preprocessing.py --config configs/config.yaml

Exit codes: 0 = success, 1 = input data not validated or leakage detected,
2 = configuration or processing error.
"""

import sys

from mlops_core.pipelines.preprocessing import main

if __name__ == "__main__":
    sys.exit(main())
