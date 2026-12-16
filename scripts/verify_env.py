"""Check that every project dependency imports and report its version.

Usage (from the project root):
    python scripts/verify_env.py
"""

from __future__ import annotations

import importlib
import os
import sys
from importlib.metadata import PackageNotFoundError, version

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# (distribution name, import name)
PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("mlflow", "mlflow"),
    ("dvc", "dvc"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("evidently", "evidently"),
    ("psycopg", "psycopg"),
    ("sqlalchemy", "sqlalchemy"),
    ("pyyaml", "yaml"),
    ("python-dotenv", "dotenv"),
    ("joblib", "joblib"),
    ("pytest", "pytest"),
    ("httpx", "httpx"),
    ("mlops-core", "mlops_core"),
]


def main() -> int:
    print(f"Python {sys.version.split()[0]} at {sys.executable}\n")
    failures = 0
    for dist, module in PACKAGES:
        try:
            importlib.import_module(module)
            print(f"OK    {dist:<14} {version(dist)}")
        except (ImportError, PackageNotFoundError) as exc:
            failures += 1
            print(f"FAIL  {dist:<14} {type(exc).__name__}: {exc}")

    print(f"\n{len(PACKAGES) - failures}/{len(PACKAGES)} packages OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
