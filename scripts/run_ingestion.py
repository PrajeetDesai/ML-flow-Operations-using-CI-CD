"""Run the data ingestion stage.

Usage (from the project root):
    python scripts/run_ingestion.py
    python scripts/run_ingestion.py --config configs/config.yaml

Exit codes: 0 = success, 1 = data validation failed, 2 = configuration/schema/ingestion error.
"""

import sys

from mlops_core.pipelines.data_ingestion import main

if __name__ == "__main__":
    sys.exit(main())
