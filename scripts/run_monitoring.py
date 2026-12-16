"""Monitor data quality, data drift and prediction drift with Evidently.

Run from the project root:
    python scripts/run_monitoring.py                      # the API's prediction log, last 7 days
    python scripts/run_monitoring.py --days 1
    python scripts/run_monitoring.py --current batch.csv  # a CSV, Parquet or JSON Lines file

Reports: artifacts/reports/monitoring/<UTC time>/ (HTML reports, summary.json, summary.md).
Exit codes: 0 = no alert, 1 = alert (drift or data quality), 2 = no data, too little data, or an error.
"""

import sys

from mlops_core.pipelines.monitoring import main

if __name__ == "__main__":
    sys.exit(main())
