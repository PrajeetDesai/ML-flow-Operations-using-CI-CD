"""Inspect the MLflow model registry and promote models (the tracking server must be running).

Usage (from the project root):
    python scripts/model_registry.py list
    python scripts/model_registry.py show [VERSION | --alias candidate]
    python scripts/model_registry.py promote [--dry-run]
    python scripts/model_registry.py promote --version N [--force]
    python scripts/model_registry.py sync

Exit codes: 0 = success (promote: promoted), 1 = promote: champion kept, 2 = configuration error or
no such model/version/alias, 3 = tracking server unreachable or MLflow error.
"""

import sys

from mlops_core.tracking.registry_cli import main

if __name__ == "__main__":
    sys.exit(main())
