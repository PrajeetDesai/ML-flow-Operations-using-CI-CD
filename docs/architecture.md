# Architecture

## Components

| Component | Location | Responsibility |
|---|---|---|
| Configuration | `configs/config.yaml`, `src/mlops_core/config.py` | One validated `AppConfig` object; environment variables override YAML |
| Data | `src/mlops_core/data/` | Ingestion (`ingestion.py`), CSV/Parquet input/output (`io.py`), data contract (`schema.py`), quality checks (`validation.py`), JSON/Markdown reports (`report.py`) |
| Ingestion stage | `src/mlops_core/pipelines/data_ingestion.py`, `scripts/run_ingestion.py` | Fetch the Wine dataset, save `data/raw/wine.csv`, validate against `configs/schemas/wine.yaml`, write the report, log to `logs/ingestion.log` |
| Preprocessing | `src/mlops_core/preprocessing/` | Feature/target split, stratified train/test split, leakage checks (`split.py`); scikit-learn preprocessing `Pipeline` builder and fitted-parameter export (`transformers.py`) |
| Preprocessing stage | `src/mlops_core/pipelines/preprocessing.py`, `scripts/run_preprocessing.py` | Load validated raw data, split, fit on train only, save `data/processed/{train,test}.csv`, `preprocessing_config.json` and `artifacts/models/preprocessor.joblib` |
| Models | `src/mlops_core/models/` | Candidate registry (`registry.py`), metrics, confusion matrices and CV (`evaluation.py`), training and CV-based selection (`training.py`), Markdown report (`report.py`), joblib persistence |
| Training stage | `src/mlops_core/pipelines/training.py`, `scripts/run_training.py` | Load verified processed data, compare Logistic Regression and Random Forest by training-set CV, evaluate on test, save `artifacts/models/model.joblib` and `artifacts/reports/training/`, then log the run to MLflow |
| Tracking client | `src/mlops_core/tracking/mlflow_tracking.py` | Experiment setup, one parent run per training execution with a nested run per candidate, model logging (skops format) and registration as a new `wine-classifier` version |
| Model registry | `src/mlops_core/tracking/model_registry.py`, `registry_cli.py`, `scripts/model_registry.py` | Version metadata (metrics, data lineage), `candidate`/`champion` aliases, the promotion rule and its recorded decisions, loading a version for inference |
| Batch prediction | `src/mlops_core/pipelines/prediction.py`, `scripts/predict.py` | Score a CSV/Parquet file with the champion (or a pinned version); output records the model version |
| Tracking server | `src/mlops_core/tracking/server.py`, `scripts/start_mlflow_server.py`, `scripts/local_postgres.ps1` | Start `mlflow server` on the PostgreSQL backend store, with artifacts in `mlartifacts/` and `MLFLOW_WORKERS` workers; run a portable local PostgreSQL |
| Native services | `scripts/start_mlops.ps1`, `scripts/stop_mlops.ps1`, `scripts/mlops_services.ps1`, `scripts/service_settings.py` | Start PostgreSQL, MLflow and the API on Windows without Docker, in the background with the project's `.venv`; health checks, no duplicates, process records in `.run/` (PID and start time), separate logs in `logs/services/`, clean-up after a failed start, and a stop that touches only the processes it started |
| Model cache | `src/mlops_core/tracking/model_cache.py` | Keep each downloaded model version on disk once, keyed by registry version, source and tracking server, with a SHA-256 manifest; verify before use, download atomically, keep the newest few |
| Prediction log | `src/mlops_core/monitoring/prediction_log.py` | The API appends every prediction (inputs, class, probabilities, model version, request ID) to daily JSON Lines files in `data/monitoring/predictions/`; reading tolerates bad lines and filters by time window. No Evidently import, so the API image does not need it |
| Monitoring | `src/mlops_core/monitoring/current_data.py`, `reports.py`, `drift.py` | Check incoming rows against the data contract (per-column problem counts, invalid rows kept for export); Evidently reports for data quality, feature drift and prediction drift, and the numbers taken from them |
| Monitoring stage | `src/mlops_core/pipelines/monitoring.py`, `scripts/run_monitoring.py` | Build the reference (training split + the pipeline model's predictions), load the log or a file, run the reports, decide the status (ok / alert / insufficient_data / no_data / error, exit 0 / 1 / 2), write `artifacts/reports/monitoring/<run>/`, `latest.json`, `history.jsonl` |
| API | `api/` | FastAPI service for the champion: `GET /health`, `GET /model-info`, `POST /predict`. `model_service.py` loads the champion at startup through the model cache, checks its features match the request schema and its predictions are valid, retries temporary failures with exponential backoff and bounded HTTP timeouts, and retries later if loading failed; `schemas.py` holds the Pydantic request/response contract, which follows `configs/schemas/wine.yaml`; `main.py` builds the app (factory), its OpenAPI docs and JSON error responses (422/503/500) |
| Containers (optional legacy) | `docker-compose.yml`, `docker/api/`, `docker/mlflow/`, `.dockerignore` | Not required by anything else. The whole stack on a Docker host: PostgreSQL, the MLflow server, the API, and an on-demand training job (`scripts/train_and_promote.py`) in the API image |
| Continuous integration and delivery | `.github/workflows/ci.yml`, `.github/scripts/`, `scripts/build_release.py`, `constraints.txt`, `requirements-dev.txt` | GitHub Actions without Docker on pushes and pull requests to `main` and on demand, on Linux and Windows: environment check, `pip check`, compilation, Ruff and the complete test suite with the exact package versions; the pipeline on the real config with a byte-for-byte DVC data check and a model quality gate; then a versioned release ZIP with checksums as an artifact; one `CI result` check. Failures become annotations, job summaries and artifacts |
| Pipeline and data versioning | `dvc.yaml`, `dvc.lock`, `.dvc/config`, `.dvc/config.local` | Run ingest → preprocess → train when their code, data or parameters change; version datasets, preprocessor, model and reports in the DVC cache and the remote, which each machine sets in its own untracked `.dvc/config.local` |

## Data flow

```
data/raw ──► ingestion + validation ──► preprocessing ──► data/processed
                                                │
                                                ▼
                                            training ──► artifacts/models, artifacts/reports/training
                                                │
                                                ▼  HTTP (MLflow REST API)
                                    MLflow tracking server ──► PostgreSQL: experiments, runs, params,
                                                │                          metrics, model registry
                                                └──────────► mlartifacts/: models, reports
                                                │
                                                ▼
                registered model wine-classifier: versions 1..N, alias candidate = newest
                                                │
                                                ▼  model_registry.py promote (only if better on the same test data)
                                     alias champion ──► predict.py (batch), API: /predict, /model-info
                                                │
                           API /predict ──► data/monitoring/predictions/*.jsonl (prediction log)
                                                │        ▲ reference: training split + model predictions
                                                ▼        │
                  run_monitoring.py (Evidently) ──► artifacts/reports/monitoring/<run>/:
                                                    data quality, data drift, prediction drift,
                                                    summary; exit 0 ok / 1 alert / 2 no data, error
```

`dvc repro` runs the first three boxes as the stages `ingest`, `preprocess` and `train`. Each stage
reads only files the previous stage wrote and declares them as dependencies, so DVC reruns exactly the
stages affected by a change. Every output is stored by content hash in `.dvc/cache` and pushed to the
remote. `dvc.lock` records which version is current.

Training talks to MLflow only through the tracking server's HTTP API. It needs no database
credentials and no access to the artifact folder. Training checks the server before fitting anything.
A failure to log is exit code 3, separate from data errors (1) and configuration or training
errors (2).

## Design rules

- **Reusable code lives in `src/mlops_core`.** Scripts, the API and future pipelines import from it;
  they do not duplicate logic.
- **Library code does not configure logging.** Modules call `get_logger(__name__)`; entry points
  call `configure_logging()` once.
- **Configuration is explicit.** Functions take values as arguments. `get_config()` is called at the
  edges (API, scripts), which keeps components testable.
- **Generated files stay out of Git.** `data/` and `artifacts/` are versioned with DVC, and only
  `dvc.lock` goes into Git. `mlartifacts/`, `mlruns/` and `.env` are ignored.
- **One place for settings.** `configs/config.yaml` is both the application config and DVC's
  parameter file. Every tracked setting is written out explicitly, so no code default can change a
  result unnoticed.
- **The pipeline definition matches the code.** `tests/test_dvc_pipeline.py` checks that each stage's
  outputs are the configured paths, its data inputs come from the stage before, its parameters exist,
  and every project module it imports is a declared dependency. Exceptions: `config.py`, `utils/` and
  `tracking/`, which don't change data or models.
- **Promotion is explicit and like-for-like.** Training only proposes (`candidate`); `champion` moves
  only through `promote`. Automatic promotion compares versions only when they were scored on the
  same data. Inference resolves the alias to a version number first and loads that version, so
  every prediction names the exact model behind it.
- **Tracking does not change results.** The model and `metrics.json` are byte-identical with or
  without MLflow. Run ids are written to the separate `mlflow_run.json`.
- **CI tests where the project runs, at the verified versions.** Tests and the pipeline run on
  Windows, as on this machine, and on Linux. Every package is pinned through `constraints.txt`,
  so CI gets the same versions as development. The datasets CI builds must match `dvc.lock` byte
  for byte on both systems. CI needs no Docker and no secrets. Delivery stops at a versioned,
  checksummed release artifact: there is no deployment target, so nothing is deployed.
- **Monitoring reports problems instead of failing on them.** Bad values, unreadable log lines
  and too little data become counts, an `invalid_rows.csv` and a status in the summary. Only an
  unusable reference, a missing input or a broken configuration is an error. The exit code
  separates "look at this" (1) from "could not judge" (2), so a scheduler can act on it. Logging
  a prediction never makes `/predict` fail.
- **The API serves one fixed version and stays up without it.** It loads the champion once at
  startup and reports that version in every response, so a promotion takes effect on restart, never
  halfway through. A version's files are downloaded once and verified by hash on every later load.
  Temporary failures (MLflow down, a stalled download) are retried with backoff; permanent ones
  (no champion, an incompatible model) are not. A model that fails its prediction self-check is
  never served. If no model can be loaded, the API still starts, `/health` and `/predict` return
  503 with the reason, and the load is retried at most every 30 seconds. The app is built by `create_app()`
  rather than at import time, so tests build it with their own config and registry and never reach
  the real tracking server.

## Infrastructure

On this machine, without Docker, `scripts/start_mlops.ps1` starts PostgreSQL 17 (through
`scripts/local_postgres.ps1`), the tracking server (`scripts/start_mlflow_server.py`) and the API,
and `scripts/stop_mlops.ps1` stops them (see [setup.md](setup.md)):

```
  PostgreSQL :5432 ◄── MLflow :5000 ◄── API :8080 ◄── clients (/docs, /predict)
  (local_postgres.ps1)  (2 workers)     model cache: artifacts/model_cache/
  records: .run/<service>.json          logs: logs/services/<service>.out.log, .err.log
```

The DVC remote is a folder on this machine, set in the untracked `.dvc/config.local`.

Optionally, on a Docker host, `docker-compose.yml` runs the same stack as containers (see
[setup.md](setup.md#docker-optional-legacy-configuration)):

```
               network "database"                   network "mlflow"
  postgres:5432 ◄──────────────── mlflow:5000 ◄──────────────── api:8080 ◄── clients (/docs, /predict)
  postgres_data                   mlflow_artifacts       ▲      app_logs, prediction_logs
                                                         └───── trainer (on request): ingest, preprocess,
                                                                train, register, promote
```

- **postgres** (`postgres:17`): MLflow's backend store, persisted in the `postgres_data` volume.
  Its health check is `pg_isready`. Only mlflow can reach it.
- **mlflow** (`docker/mlflow/Dockerfile`: Python + MLflow + psycopg 3). It starts once postgres is
  healthy. It gets the `postgresql+psycopg://...` URI from `MLFLOW_BACKEND_STORE_URI`, not the
  command line, and keeps artifacts in the `mlflow_artifacts` volume, which it serves to clients
  over HTTP. `MLFLOW_SERVER_ALLOWED_HOSTS` adds the `mlflow:5000` host name used by the other
  containers to MLflow's default host list.
- **api** (`docker/api/Dockerfile`). It starts once mlflow is healthy and loads the champion over
  HTTP from `http://mlflow:5000`. It runs uvicorn on port 8080 as a non-root user. Its health check
  uses `/health`, which is 200 only when a model is loaded. Its prediction log goes to the
  `prediction_logs` volume, mounted on `/app/data/monitoring`. The Dockerfile creates that folder
  owned by the app user, because Docker would create a missing mount point owned by root.
  Monitoring itself (Evidently) runs outside the image.
- **trainer**: the same image as the api, run only on request
  (`docker compose --profile train run --rm trainer`). It writes data and local artifacts to its
  own volumes and logs, registers and promotes through MLflow, and never talks to PostgreSQL.

The containers get their settings from Compose, not from `.env`, whose URLs point at this machine.
The images hold no data, models or secrets: `.dockerignore` lets only the code, configs and the
requirements file into the build.
