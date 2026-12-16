"""Start the MLflow tracking server with the PostgreSQL backend store.

Connection settings come from .env / environment variables:
    POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST (default localhost), POSTGRES_PORT (5432),
    POSTGRES_DB (mlflow), MLFLOW_PORT (5000), MLFLOW_WORKERS (2)

Run metadata (experiments, runs, parameters, metrics, model registry) is stored in PostgreSQL;
artifacts (models, reports) are stored in <project>/mlartifacts and served by the tracking server.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

import psycopg
from dotenv import load_dotenv

from mlops_core.config import PROJECT_ROOT

DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
BACKEND_STORE_URI_VARIABLE = "MLFLOW_BACKEND_STORE_URI"  # read by `mlflow server` as --backend-store-uri
# Server worker processes. MLflow's own default is 4, each a ~220 MB Python process: on a machine with
# little free memory that starved the server, and model downloads stalled until they timed out.
WORKERS_VARIABLE = "MLFLOW_WORKERS"
DEFAULT_WORKERS = 2


def build_backend_store_uri(env: Mapping[str, str]) -> str:
    """SQLAlchemy URI for PostgreSQL via psycopg 3; user and password are URL-encoded."""
    password = env.get("POSTGRES_PASSWORD", "")
    if not password or password == "change-me":
        raise ValueError("POSTGRES_PASSWORD is not set (copy .env.example to .env and set it)")
    user = quote(env.get("POSTGRES_USER", "mlflow"), safe="")
    host = env.get("POSTGRES_HOST", "localhost")
    port = env.get("POSTGRES_PORT", "5432")
    database = env.get("POSTGRES_DB", "mlflow")
    return f"postgresql+psycopg://{user}:{quote(password, safe='')}@{host}:{port}/{database}"


def mask_password(uri: str) -> str:
    """Hide the password in a connection URI for display."""
    scheme, _, rest = uri.partition("://")
    credentials, at, location = rest.rpartition("@")
    if not at or ":" not in credentials:
        return uri
    return f"{scheme}://{credentials.split(':', 1)[0]}:***@{location}"


def check_postgres(env: Mapping[str, str], timeout: int = 5) -> str:
    """Connect once to verify the backend store is reachable; returns the server version."""
    try:
        with psycopg.connect(
            host=env.get("POSTGRES_HOST", "localhost"),
            port=env.get("POSTGRES_PORT", "5432"),
            dbname=env.get("POSTGRES_DB", "mlflow"),
            user=env.get("POSTGRES_USER", "mlflow"),
            password=env.get("POSTGRES_PASSWORD", ""),
            connect_timeout=timeout,
        ) as connection:
            return str(connection.execute("SHOW server_version").fetchone()[0])
    except psycopg.Error as exc:
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        raise ConnectionError(
            f"PostgreSQL is not reachable ({first_line}). Start it first: "
            ".\\scripts\\local_postgres.ps1 start (local) or docker compose up -d postgres"
        ) from exc


def workers_from_env(env: Mapping[str, str]) -> int:
    """MLFLOW_WORKERS as a positive whole number (DEFAULT_WORKERS when unset)."""
    value = env.get(WORKERS_VARIABLE, "").strip()
    if not value:
        return DEFAULT_WORKERS
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"{WORKERS_VARIABLE} must be a whole number of at least 1, not {value!r}")
    return int(value)


def build_server_command(artifacts_dir: Path, host: str, port: int, workers: int | None = None) -> list[str]:
    """The ``mlflow server`` command. It holds no credentials: see :func:`build_server_env`."""
    command = [
        sys.executable, "-m", "mlflow", "server",
        "--artifacts-destination", artifacts_dir.resolve().as_uri(),
        "--host", host,
        "--port", str(port),
    ]
    if workers:
        command += ["--workers", str(workers)]
    return command


def build_server_env(backend_store_uri: str, base_env: Mapping[str, str]) -> dict[str, str]:
    """Environment for ``mlflow server``. The backend URI includes the database password, so it goes in
    MLFLOW_BACKEND_STORE_URI (read by ``mlflow server``) and never on a command line, where any process
    listing would show it."""
    return {**base_env, BACKEND_STORE_URI_VARIABLE: backend_store_uri}


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Start the MLflow tracking server (PostgreSQL backend).")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default 127.0.0.1; 0.0.0.0 = all)")
    parser.add_argument("--port", type=int, default=int(os.getenv("MLFLOW_PORT", "5000")))
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument(
        "--workers", type=int, default=None,
        help=f"server worker processes (default: ${WORKERS_VARIABLE}, else {DEFAULT_WORKERS})",
    )
    parser.add_argument("--print-command", action="store_true", help="show the command (password masked) and exit")
    args = parser.parse_args(argv)

    try:
        backend_store_uri = build_backend_store_uri(os.environ)
        workers = args.workers if args.workers is not None else workers_from_env(os.environ)
        if workers < 1:
            raise ValueError(f"--workers must be at least 1, not {workers}")
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    command = build_server_command(args.artifacts_dir, args.host, args.port, workers)
    display = f"{BACKEND_STORE_URI_VARIABLE}={mask_password(backend_store_uri)} {subprocess.list2cmdline(command)}"
    if args.print_command:
        print(display)
        return 0

    try:
        version = check_postgres(os.environ)
    except ConnectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    print(f"PostgreSQL {version} reachable: {mask_password(backend_store_uri)}")
    print(f"Artifacts: {args.artifacts_dir.resolve()}")
    print(f"MLflow UI: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    print(f"Starting: {display}", flush=True)
    try:
        return subprocess.call(command, env=build_server_env(backend_store_uri, os.environ))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
