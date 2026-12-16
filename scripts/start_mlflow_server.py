"""Start the MLflow tracking server with the PostgreSQL backend store.

Prerequisites: .env with the POSTGRES_* settings, and PostgreSQL running
    (.\\scripts\\local_postgres.ps1 start   on this machine, or   docker compose up -d postgres).

Usage (from the project root):
    python scripts/start_mlflow_server.py                    # http://127.0.0.1:5000, Ctrl+C to stop
    python scripts/start_mlflow_server.py --host 0.0.0.0     # reachable from other machines (no login: trusted networks only)
    python scripts/start_mlflow_server.py --print-command    # show the command, password masked

Exit codes: 0 = stopped normally, 1 = PostgreSQL not reachable, 2 = configuration error.
"""

import sys

from mlops_core.tracking.server import main

if __name__ == "__main__":
    sys.exit(main())
