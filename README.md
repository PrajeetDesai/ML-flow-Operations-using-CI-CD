# End-to-End MLOps Project

A machine learning project that covers the full lifecycle: data versioning (DVC), experiment tracking
(MLflow on PostgreSQL), reusable preprocessing, model serving (FastAPI) and drift monitoring (Evidently).

> **Status:** data ingestion, validation, preprocessing, model training, MLflow experiment
> tracking (PostgreSQL backend), the model registry with candidate/champion promotion, batch
> inference with the champion, the DVC pipeline with data versioning, the FastAPI service that
> serves the champion, monitoring with Evidently (data quality, data drift and prediction drift on
> the API's prediction log), start and stop scripts for Windows, and CI/CD with GitHub Actions
> (verification on Linux and Windows, a pipeline run, a versioned release ZIP) are implemented.
> **Docker is not required:** everything runs natively with Python and PowerShell, and the Docker
> files are kept only as an optional legacy setup. [End-to-end verification](#end-to-end-verification)
> lists what has been tested and what still needs a push to GitHub.
>
> **Start here:** [Installation](#installation), then [Run the complete project](#run-the-complete-project).
> Problems: [Troubleshooting](#troubleshooting).

## Project structure

```
.
├── .github/
│   ├── workflows/ci.yml    CI/CD: verification and pipeline on Linux and Windows, release ZIP (GitHub Actions)
│   └── scripts/            CI helpers: JUnit summary, model quality gate, DVC data check
├── api/                    FastAPI service for the champion model
│   ├── main.py             app factory (create_app), docs metadata, error handlers, entry point
│   ├── model_service.py    loads the champion: retries with backoff, verified local cache, self-check
│   ├── schemas.py          request/response models (Pydantic), with documentation examples
│   ├── dependencies.py     per-request access to the config and the model service
│   └── routes/             health.py (GET /health), model.py (GET /model-info), predict.py (POST /predict)
├── .dvc/                   DVC settings; config.local (the remote) and cache/ are not in Git
├── artifacts/              generated outputs, not in Git (versioned with DVC)
│   ├── models/             saved models and preprocessors
│   ├── model_cache/        verified local copies of the registry versions the API loaded (not versioned)
│   └── reports/            validation, training and monitoring reports (monitoring/<run>/)
├── configs/
│   ├── config.yaml         central configuration and DVC pipeline parameters
│   └── schemas/wine.yaml   data contract: columns, types, valid values
├── data/                   datasets, not in Git (versioned with DVC)
│   ├── raw/                original, immutable input data
│   ├── processed/          cleaned / feature-ready data
│   └── monitoring/         the API's prediction log (monitoring input), not versioned
├── docker/                 optional legacy Docker setup (not required)
│   ├── api/                API image (Dockerfile, runtime requirements); also runs the training job
│   └── mlflow/             MLflow server image (adds the PostgreSQL driver)
├── docs/                   architecture and setup guides
├── logs/                   log files, not in Git (services/: logs of the services started by the scripts)
├── mlartifacts/            MLflow artifact store of the local tracking server, not in Git
├── .run/                   records of the processes start_mlops.ps1 started, not in Git
├── scripts/                command-line helpers
│   ├── start_mlops.ps1     start PostgreSQL, MLflow and the API on this machine (no Docker)
│   ├── stop_mlops.ps1      stop what start_mlops.ps1 started
│   ├── mlops_services.ps1  functions shared by the two (process records, ports, health checks)
│   ├── service_settings.py the settings the scripts use, resolved like the Python code does
│   ├── build_release.py    versioned release ZIP with a manifest and SHA-256 (CI runs it too)
│   ├── run_ingestion.py    data ingestion + validation stage
│   ├── run_preprocessing.py  split + scaling stage
│   ├── run_training.py     model training, comparison and selection stage (+ MLflow logging)
│   ├── start_mlflow_server.py  MLflow tracking server on the PostgreSQL backend
│   ├── model_registry.py   registry: version history, details, promotion, metadata sync
│   ├── predict.py          batch predictions with the champion (or any registered version)
│   ├── run_monitoring.py   data quality, data drift and prediction drift reports (Evidently)
│   ├── train_and_promote.py  ingest -> preprocess -> train -> promote (the Docker training job)
│   ├── local_postgres.ps1  portable PostgreSQL for this machine (setup/start/stop/status)
│   ├── verify_env.py       check that all dependencies import
│   └── check_services.py   check PostgreSQL, MLflow and the API (health, predictions, champion)
├── src/mlops_core/         installable Python package with reusable components
│   ├── config.py           YAML + environment config, validated with Pydantic
│   ├── data/               ingestion, load/save (CSV, Parquet), schema, validation, reports
│   ├── pipelines/          pipeline stages (data_ingestion, preprocessing, training), batch prediction, monitoring
│   ├── preprocessing/      feature/target split, stratified split + leakage checks, sklearn pipelines
│   ├── models/             model registry, training, evaluation, selection, reports, persistence
│   ├── monitoring/         prediction log, checks of incoming data, Evidently reports
│   ├── tracking/           MLflow experiment logging, model registry (aliases, promotion, loading), model cache, server launcher
│   └── utils/              logging
├── tests/                  pytest suite
├── dvc.yaml                DVC pipeline: ingest -> preprocess -> train
├── dvc.lock                hashes of the last pipeline run: the current data and model version
├── .dvcignore              files DVC ignores (Python bytecode)
├── .gitattributes          LF line endings, so source hashes in dvc.lock match on every checkout
├── docker-compose.yml      optional legacy: PostgreSQL + MLflow + API containers, and the training job
├── .dockerignore           optional legacy: what the API image build may see (no .env, data or models)
├── .env.example            environment variable template (Docker-only settings commented out)
├── pyproject.toml          package metadata, pytest and Ruff settings
├── requirements.txt        pinned dependencies
├── requirements-dev.txt    development tools (Ruff)
└── constraints.txt         every package's verified version, direct and indirect (CI installs with it)
```

## Installation

| Prerequisite | Version | Needed for |
|---|---|---|
| Python | 3.11 or 3.12 (verified with 3.12.10) | everything |
| Git | any recent version | version history; DVC records data versions through it |
| PowerShell | Windows PowerShell 5.1 or later | the start and stop scripts, the local PostgreSQL server |
| Docker | **not required** | only the optional legacy container setup |

Nothing needs administrator rights, Docker or any other locally installed CI/CD tool.

**Windows (PowerShell),** from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1                                   # in every new terminal (VS Code terminals do it for you)
python -m pip install -r requirements.txt -c constraints.txt   # the exact versions the project was verified with
python -m pip install --no-deps -e .                           # the project package, mlops_core (editable)
Copy-Item .env.example .env                                    # then set POSTGRES_PASSWORD (letters and digits)
python scripts/verify_env.py                                   # every dependency imports: all lines OK
```

**Linux or macOS (bash):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints.txt
python -m pip install --no-deps -e .
cp .env.example .env                                           # then set POSTGRES_PASSWORD
python scripts/verify_env.py
```

**DVC remote (once per machine).** The remote's folder is machine-specific, so it is configured in
the untracked `.dvc/config.local` rather than in `.dvc/config`:

```powershell
dvc remote add --local --default localstorage "$env:LOCALAPPDATA\mlops-dvc-remote"
dvc remote list                                                # localstorage and its folder
```

The PowerShell scripts are for Windows. On Linux or macOS, point the `POSTGRES_*` values in `.env` at
a PostgreSQL server (from the system's packages, for example) and start MLflow and the API as in the
manual alternative below.

## Run the complete project

Everything runs natively on Windows, without Docker or administrator rights. Open PowerShell in the
project folder (in VS Code: **Terminal > New Terminal**, which activates `.venv`).

**1. One-time setup** (after [Installation](#installation))

```powershell
.\.venv\Scripts\Activate.ps1                    # if the terminal did not activate it
.\scripts\local_postgres.ps1 setup              # downloads PostgreSQL 17, creates the 'mlflow' database
```

**2. Start the services:** PostgreSQL, the MLflow tracking server and the API

```powershell
.\scripts\start_mlops.ps1
```

The script checks `.env` and the settings, starts only what is not running yet, waits until each
service answers its health check and prints a summary. Exit code **0**: everything is healthy.
**1**: a service could not start (the end of its log is shown). **2**: the API runs but has no model
loaded, which is normal until a champion is promoted (step 3).

| Service | Address | Logs |
|---|---|---|
| PostgreSQL | localhost:5432 | `%LOCALAPPDATA%\mlops-postgres\postgres.log` |
| MLflow UI and tracking server | http://127.0.0.1:5000 | `logs\services\mlflow.out.log`, `mlflow.err.log` |
| API and its documentation | http://127.0.0.1:8080/docs | `logs\services\api.out.log`, `api.err.log`, `logs\api.log` |

**3. Pipeline, data versions and model registry**

```powershell
python scripts/check_services.py --skip-api   # PostgreSQL and MLflow report OK
dvc repro                                     # ingest + validate -> preprocess -> train: logs an MLflow run, registers a 'candidate' version
dvc status                                    # "Data and pipelines are up to date."
dvc push                                      # data and model versions to the DVC remote
dvc status --cloud                            # "Cache and remote 'localstorage' are in sync."
dvc metrics show                              # test and cross-validation scores of the selected model
python scripts/model_registry.py list         # every registered version with its metrics and aliases
python scripts/model_registry.py promote      # candidate -> champion if it scores better (exit code 1: champion kept)
```

`dvc repro` reruns only the stages whose code, data or parameters changed; `dvc repro --force` reruns
all three. Each run of the train stage registers a new version. After a promotion, restart the API so
that it serves the new champion:

```powershell
.\scripts\stop_mlops.ps1 -KeepPostgres; .\scripts\start_mlops.ps1
```

**4. Predictions, checks and monitoring**

```powershell
# One prediction. In Windows PowerShell, `curl` is an alias of Invoke-WebRequest: use Invoke-RestMethod.
$wine = '{"instances": [{"alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6, "magnesium": 127.0, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04, "od280_od315_of_diluted_wines": 3.92, "proline": 1065.0}]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/predict -ContentType "application/json" -Body $wine | ConvertTo-Json -Depth 5

python scripts/predict.py --input data/raw/wine.csv   # batch predictions with the champion -> artifacts/predictions/
python scripts/check_services.py                      # PostgreSQL, MLflow, API health and predictions: all OK
python scripts/run_monitoring.py                      # the API's prediction log vs. the training data -> artifacts/reports/monitoring/<run>/
python -m pytest                                      # the test suite
python scripts/build_release.py                       # the release ZIP -> dist/
```

`run_monitoring.py` exits with 0 when everything is fine, 1 on an alert (drift or a data-quality
problem) and 2 on an error. To check a file instead of the API's log:
`python scripts/run_monitoring.py --current path\to\batch.csv`.

**5. Stop**

```powershell
.\scripts\stop_mlops.ps1                  # the API, MLflow and PostgreSQL
.\scripts\stop_mlops.ps1 -KeepPostgres    # only the API and MLflow
```

How the scripts manage the services:

- **Nothing runs twice.** Each service they start is recorded in `.run\<name>.json`. Running
  `start_mlops.ps1` again reuses what is running. A port already in use by another program is
  reported, and that program is neither used nor stopped.
- **Only their own processes are stopped.** A process is stopped only if both its process id and its
  start time match the record, so a program that later got the same id is never touched. Services
  that were running before `start_mlops.ps1` (started by hand or by VS Code) are left running.
- **Separate logs.** Each service writes `logs\services\<name>.out.log` and `<name>.err.log`; the
  previous run's logs are kept as `*.previous.log`.
- **Failed starts are cleaned up.** If a service exits, or is not healthy within `-TimeoutSeconds`
  (default 180), the script shows the end of its log, stops what it started for that service and
  exits with 1.
- **Safe shutdown.** PostgreSQL is stopped with `pg_ctl stop -m fast`: open transactions are rolled
  back and the data is flushed to disk. MLflow and the API keep no unsaved state of their own (MLflow
  writes everything to PostgreSQL and `mlartifacts`), so they are stopped at once.
- `-SkipApi` starts only PostgreSQL and MLflow, which is enough for training and the registry.

**Manual alternative** (one terminal per service; also how to run on Linux or macOS):
`.\scripts\local_postgres.ps1 start`, then `python scripts/start_mlflow_server.py`, then
`python -m api.main`. Ctrl+C stops the last two.

**Optional legacy: Docker Compose.** Docker is not required. The Compose files are kept for hosts
that have Docker; see [Containers (optional legacy)](#containers-docker-compose-optional-legacy).

**Publish to GitHub.** The project is published at <https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD> (branch `main`), where the CI/CD
workflow runs on every push (see
[Continuous integration and delivery](#continuous-integration-and-delivery-github-actions)). To publish
a copy elsewhere: the repository is set to `user.useConfigOnly=true`, so Git refuses to commit until you
choose the name and email that GitHub will show. Without it, Git would make up an identity from your Windows account
name and computer name. GitHub's private address, `<id>+<username>@users.noreply.github.com`
(GitHub: **Settings > Emails**), keeps your work email out of the history.

```powershell
git config user.name "<your name>"
git config user.email "<your GitHub email or noreply address>"
git add .
git status                                            # check: no .env, data, logs or .dvc/config.local listed
git commit -m "End-to-end MLOps project"
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main                               # then open the repository's Actions tab: workflow "CI"
```

The DVC remote is configured in the untracked `.dvc/config.local`, so its folder path stays out of Git.

## Data ingestion and validation

```powershell
python scripts/run_ingestion.py
```

This runs the stage end to end:

1. Loads the scikit-learn **Wine** dataset (178 rows, 13 features, 3 classes). It is bundled with
   scikit-learn, so no download is needed.
2. Standardizes column names to snake_case, for example `od280/od315_of_diluted_wines` becomes
   `od280_od315_of_diluted_wines`.
3. Saves `data/raw/wine.csv`. The file is written to a temporary file first and then moved into place,
   so a failed run never leaves a partial file. A rerun logs whether the content changed (SHA-256).
4. Reads the file back and validates it against the data contract `configs/schemas/wine.yaml`:
   row count, expected columns, data types, missing values, duplicates and invalid values
   (non-numeric, infinite, negative measurements, alcohol above 100 %, labels other than 0/1/2).
5. Writes `artifacts/reports/data_validation/wine_validation_report.json` and `.md`.
6. Logs every step to the console and to `logs/ingestion.log`.

| Exit code | Meaning |
|---|---|
| 0 | Data ingested and validation passed |
| 1 | Validation failed. The report is still written; see its "Issue details" section |
| 2 | Configuration, schema or ingestion error |

## Data preprocessing

```powershell
python scripts/run_preprocessing.py      # run after run_ingestion.py
```

1. Loads `data/raw/wine.csv` **only if** its validation report passed and its SHA-256 still matches
   the file. Data edited after validation is refused.
2. Separates the 13 features from `target`.
3. Makes a stratified train/test split (`preprocessing.test_size`, `random_state`, `stratify` in
   `configs/config.yaml`): 142 train / 36 test rows with the same class proportions.
4. Fits a scikit-learn `Pipeline` (median imputer + `StandardScaler`) on the **training rows only**
   and transforms the test rows with the training statistics.
5. Saves:

| Output | Content |
|---|---|
| `data/processed/train.csv`, `test.csv` | Scaled features + target |
| `artifacts/models/preprocessor.joblib` | Fitted pipeline, reused for training and inference |
| `data/processed/preprocessing_config.json` | Settings, split row numbers, class distributions, fitted means/scales, leakage checks, checksums, library versions |

**Leakage safeguards:** the split happens before any fitting. The stage checks that the target is not
among the features and that no row (by index or identical feature values) is in both sets.

**Reproducibility:** fixed `random_state`, no timestamps in outputs. A rerun produces byte-identical files.

Exit codes: 0 = success, 1 = input not validated or leakage detected, 2 = configuration/processing error.

## Model training

```powershell
python scripts/run_training.py           # run after run_preprocessing.py
```

1. Loads `data/processed/train.csv`, `test.csv` and the fitted preprocessor, after checking their
   checksums against `preprocessing_config.json` and that train/test rows do not overlap.
2. Trains the candidates in `training.models` (Logistic Regression, Random Forest) with a fixed
   `random_state`.
3. **Selects the model by 5-fold stratified cross-validation on the training set**, using macro F1.
   Scaling is refit inside every fold. The test set is never used for choosing.
4. Evaluates every model once on the held-out test set: accuracy, macro precision/recall/F1,
   confusion matrix and classification report.
5. Saves:

| Output | Content |
|---|---|
| `artifacts/models/model.joblib` | Fitted preprocessor + selected classifier; accepts raw feature values |
| `artifacts/reports/training/metrics.json` | CV and test metrics, confusion matrices, classification reports, selection rationale, hyperparameters, checksums, versions |
| `artifacts/reports/training/scores.json` | Headline scores only (selected model, CV and test metrics, each candidate's F1): the DVC metrics file |
| `artifacts/reports/training/model_comparison.md` | Readable comparison report |
| `artifacts/reports/training/mlflow_run.json` | MLflow run id, run URL and registered model version of the run that produced `model.joblib`; `{"tracked": false}` when trained without MLflow |

6. Logs the run to MLflow and registers the selected model as a new version of `wine-classifier`
   (see [Experiment tracking](#experiment-tracking-mlflow--postgresql)).

When the winning margin is smaller than the fold-to-fold standard deviation, the report says the
models perform comparably. A rerun with the same inputs produces byte-identical model and metrics
files. Run ids live in the separate `mlflow_run.json`, so they don't break this.

The tracking server must be running before training starts. Training checks it first and stops before
fitting anything if the server can't be reached. To train without tracking, use
`python scripts/run_training.py --no-mlflow` or set `mlflow.enabled: false`.

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 1 | Processed data missing, changed or leaking |
| 2 | Configuration or training error |
| 3 | MLflow tracking failed (server unreachable, or MLflow rejected a request) |

## Configuration

- `configs/config.yaml` holds the defaults. Relative paths resolve from the project root.
- Environment variables override it: `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `API_HOST`,
  `API_PORT`, `LOG_LEVEL`. `MLOPS_CONFIG_PATH` selects a different YAML file.
- `get_config()` loads `.env` first (real environment variables win), so values in `.env` apply to
  scripts and the API automatically. The stage scripts load it with `--config` too.
- The `data`, `preprocessing` and `training` sections are also the DVC pipeline parameters (see
  [Pipeline and data versioning](#pipeline-and-data-versioning-dvc)).

```python
from mlops_core.config import get_config

config = get_config()
config.paths.raw_data_dir          # absolute Path
config.mlflow.tracking_uri
```

## Experiment tracking (MLflow + PostgreSQL)

MLflow stores experiment, run and model-registry metadata in **PostgreSQL**. Artifacts (models,
reports) go to a file store that the tracking server serves. Clients never need direct access to the
artifact folder or the database.

### Start the services (this machine, no Docker)

```powershell
.\scripts\local_postgres.ps1 setup     # first time only: downloads PostgreSQL 17, creates the 'mlflow' DB
.\scripts\start_mlops.ps1 -SkipApi     # PostgreSQL + MLflow in the background; .\scripts\stop_mlops.ps1 stops them
python scripts/check_services.py --skip-api   # optional: PostgreSQL and MLflow report OK
```

Or run the server in a terminal of its own: `.\scripts\local_postgres.ps1 start`, then
`python scripts/start_mlflow_server.py` (Ctrl+C stops it). Then train
(`python scripts/run_training.py`) and open the dashboard at **http://127.0.0.1:5000**.

- `local_postgres.ps1` runs PostgreSQL as your own user, from `%LOCALAPPDATA%\mlops-postgres`.
  It needs no admin rights, installs no Windows service and listens on localhost only. It uses the
  `POSTGRES_*` values from `.env` and checks the EnterpriseDB code signature before using the download.
- `start_mlflow_server.py` checks PostgreSQL first, then runs `mlflow server` with
  `--artifacts-destination mlartifacts/`. It passes the `postgresql+psycopg://...` backend URI in the
  `MLFLOW_BACKEND_STORE_URI` environment variable, so the password never appears in process
  listings. It binds to 127.0.0.1:5000. `--print-command` shows the command with the password masked.
  `--host 0.0.0.0` exposes the server to the network, which has no login, so use it on trusted
  networks only.
- **Workers.** The server runs `MLFLOW_WORKERS` worker processes (`.env`), 2 by default
  (`--workers` overrides it). MLflow's own default is 4, each about 220 MB of memory. On a machine with
  little free memory that slowed the server down until model downloads stalled; see
  [Loading the model reliably](#loading-the-model-reliably).

The optional Docker setup runs the same pair in containers; see
[Containers (optional legacy)](#containers-docker-compose-optional-legacy).

### What each training run records

| Where in MLflow | Content |
|---|---|
| Experiment `end-to-end-mlops` | One **parent run** (`wine-training`) per execution of `run_training.py`; the experiment keeps the full history |
| Parent run: parameters | dataset, candidates, selected model, selection metric, CV folds, random states, split settings, row and feature counts |
| Parent run: metrics | CV mean/std and test accuracy, precision, recall and F1 of the selected model |
| Parent run: tags | SHA-256 of raw, train and test data, preprocessor and model; library versions; close-call flag |
| Parent run: datasets | train (`training`) and test (`evaluation`) sets with their digests |
| Parent run: artifacts | `reports/`: metrics.json, model_comparison.md, preprocessing_config.json, validation report |
| Parent run: model | Preprocessor + selected classifier (accepts raw features), with signature and input example |
| Nested run per candidate | Hyperparameters; CV and test metrics; per-fold scores (`cv_*_fold`, step = fold); confusion matrix and classification reports under `evaluation/`; the candidate's own model |
| Model registry | Every run registers a new **version of `wine-classifier`** and points the `candidate` alias at it (see [Model registry](#model-registry)) |

Models are stored in MLflow's **skops** format, not pickle, so loading one cannot run arbitrary code.
`SKOPS_TRUSTED_TYPES` in `src/mlops_core/tracking/mlflow_tracking.py` lists the two plain data types
the models need.

**Settings:** `mlflow` in `configs/config.yaml`. `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME`
override it. MLflow's anonymous usage telemetry is turned off through `MLFLOW_DISABLE_TELEMETRY=true`
in `.env`. Tests never touch the real server: they use a temporary SQLite store.

## Model registry

The registry is MLflow's Model Registry on the tracking server, stored in PostgreSQL. It holds one
registered model, `wine-classifier`, with a numbered version for every training run, and two aliases:

| Alias | Points to | Moved by |
|---|---|---|
| `candidate` | The newest trained version, waiting for a promotion decision | Every training run |
| `champion` | The version used for inference | Promotion only |

```powershell
python scripts/model_registry.py list                 # version history: metrics, test data, aliases, decisions
python scripts/model_registry.py show                 # the champion in detail (or: show 4, show --alias candidate)
python scripts/model_registry.py promote --dry-run    # what promotion would decide
python scripts/model_registry.py promote              # candidate -> champion, if it is better
python scripts/model_registry.py promote --version 3 --force   # explicit choice, e.g. a rollback
python scripts/predict.py --input data/raw/wine.csv   # batch predictions with the champion
```

**What each version stores.** The description is the selection rationale. Version tags hold:

- the model type;
- the selected model's test and CV metrics (`metric.test_f1`, `metric.cv_f1_mean`, ...);
- the SHA-256 of the raw, train and test data, the preprocessor and the model file, copied from the
  training run;
- the latest promotion decision with its time and reason.

**Promotion rule** (`mlflow.promotion` in `configs/config.yaml`). The candidate replaces the champion
only if its `test_f1` is higher by more than `min_improvement` (default 0, so a tie keeps the
champion). Both versions must have been scored on the same test data, checked by the test set's
SHA-256. Otherwise the scores aren't comparable and the champion stays; `--version N --force`
promotes anyway. The first promotion simply makes the candidate the champion.

| Recorded on | Tags |
|---|---|
| Promoted version | `promotion_decision` = promoted or forced, `promoted_at`, `promoted_over` (previous champion), `promotion_reason` |
| Replaced champion | `retired_at`, `replaced_by` |
| Rejected candidate | `promotion_decision` = rejected, `evaluated_at`, `promotion_reason`; it stays `candidate` |

Exit codes of `model_registry.py`:

| Code | Meaning |
|---|---|
| 0 | Done; for `promote`, the version is now champion |
| 1 | `promote`: champion kept |
| 2 | No such version or alias, or a configuration error |
| 3 | Tracking server unreachable or MLflow error |

These codes make it easy to script, for example: retrain, and deploy only if the promotion succeeded.

**Loading the champion for inference:**

```python
from mlops_core.config import get_config
from mlops_core.tracking.model_registry import load_champion

champion = load_champion(get_config().mlflow)    # resolves the alias, then loads that exact version
champion.version                                 # e.g. "5"
champion.model.predict(raw_features)             # preprocessor + classifier: raw feature columns in
```

Plain MLflow works too: `mlflow.sklearn.load_model("models:/wine-classifier@champion")`.
`predict.py` keeps the input columns and adds `prediction` and `model_version`, writing to
`artifacts/predictions/` by default. Its exit codes: 0 success, 1 bad input, 2 configuration error,
3 no champion or no server.

`model_registry.py sync` copies the metrics and lineage tags from each version's training run again.
Use it after changing which metadata versions carry.

## Model serving (FastAPI)

```powershell
python -m api.main                                                  # http://127.0.0.1:8080
uvicorn api.main:create_app --factory --reload --port 8080          # while developing
```

Start the MLflow tracking server first. At startup the API loads the registry's **champion** once
and keeps it in memory. It resolves the alias to a version number and loads that exact version, so
every response names the version that produced it. To serve a newly promoted champion, restart the
API. Host and port come from `api` in `configs/config.yaml` (`API_HOST`, `API_PORT`). Logs go to the
console and `logs/api.log`.

### Loading the model reliably

**What went wrong before.** The API once failed to start: downloading the champion's files from the
tracking server timed out after exactly 120 seconds (`Read timed out`). 120 s is MLflow's default
request timeout, and the server's own log showed it had answered the request, so the transfer
stalled midway. The server was running MLflow's default of 4 workers (about 1.1 GB) on a machine with
about 0.9 GB of free memory. On top of that, the API downloaded the model again on every start, and it
did not retry a stalled download. The same download succeeded in under a second once the server was
not starved, so the fix tackles the cause and contains the effect. It does not just raise the
timeout.

**What the API does now:**

- **Fewer server workers.** The tracking server runs 2 workers by default (`MLFLOW_WORKERS`).
- **Temporary failures are retried with backoff.** These are an unreachable server and a failed or
  stalled download. At startup the API makes 3 attempts, waiting 2 s and then 4 s. Permanent failures
  are not retried at once: retrying within seconds cannot fix a missing champion or a model that does
  not fit the API.
- **Each request is bounded.** Every MLflow HTTP request gives up after 30 s without data (instead of
  120 s), and MLflow's own retries are limited to 2 (instead of 7). A stall then fails fast and the
  API retries it.
- **Each version is downloaded once.** It is kept in `artifacts/model_cache/`, so restarts download
  nothing and need the server only to look up which version is the champion. Every file's SHA-256 is
  checked before use, and a damaged copy is deleted and downloaded again. An interrupted download
  leaves nothing behind, because a version is stored under a temporary name and renamed only when
  complete. The 3 most recently used versions are kept.
- **Self-check before serving.** The model must take exactly the API's 13 features. On 3 known samples
  it must return valid classes and finite probabilities that sum to 1. A model that fails is never
  served.
- **No model, no predictions.** While no model is loaded, `/health`, `/model-info` and `/predict`
  return 503 with the reason. The API keeps running and retries on a later request, at most every 30
  seconds, so it recovers without a restart once MLflow is back. A loaded model stays in memory, so a
  tracking server that goes down later does not stop the predictions.

| `api.model_loading` in `configs/config.yaml` | Default | Meaning |
|---|---|---|
| `attempts` | 3 | Attempts at startup (temporary failures only) |
| `initial_backoff_seconds`, `max_backoff_seconds` | 2, 30 | Wait before the 2nd attempt, doubling each time, up to the maximum |
| `request_timeout_seconds` | 30 | Each MLflow HTTP request gives up after this long without data |
| `http_max_retries` | 2 | MLflow's own retries of a failed HTTP request |
| `retry_interval_seconds` | 30 | After startup, while no model is loaded: retry at most this often, on a request |
| `cache` | true | Keep downloaded versions in `paths.model_cache_dir` (`artifacts/model_cache`) |

Values you set yourself in `MLFLOW_HTTP_REQUEST_TIMEOUT` or `MLFLOW_HTTP_REQUEST_MAX_RETRIES` take
precedence. `tests/test_model_loading.py` covers temporary and permanent failures, the backoff, a
download that really stalls, the cache (reuse, damage, interrupted downloads) and the self-check.

| Endpoint | Returns |
|---|---|
| `GET /health` | **200** `status: ok` with the served version; **503** `status: unavailable` with the reason (server down, no champion yet) |
| `GET /model-info` | Name, version, alias and URI of the served model, model type, selection rationale, test and CV metrics, data and model SHA-256 lineage, latest promotion decision |
| `POST /predict` | For 1 to 1000 samples: predicted class and the probability of each class, plus the model name, version and alias and a `request_id`. Each sample is appended to the prediction log for [monitoring](#monitoring-evidently) |
| `GET /docs`, `/redoc` | Interactive documentation (Swagger UI) and ReDoc; `GET /` redirects to `/docs` |

```powershell
Invoke-RestMethod http://127.0.0.1:8080/predict -Method Post -ContentType application/json -Body '{
  "instances": [{"alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
    "magnesium": 127, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28,
    "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04,
    "od280_od315_of_diluted_wines": 3.92, "proline": 1065}]}' | ConvertTo-Json -Depth 5
```

```json
{"request_id": "d6e9de9b783d4f1895c6c4b30a7ce725",
 "model": {"name": "wine-classifier", "version": "5", "alias": "champion"},
 "predictions": [{"predicted_class": 0, "probabilities": {"0": 0.999673, "1": 0.000297, "2": 0.00003}}]}
```

**Input validation.** Each sample needs all 13 measurements of the data contract
(`configs/schemas/wine.yaml`), in raw units; the model's own preprocessor scales them. Values must
be JSON numbers (not text, booleans or null), finite and not negative, and alcohol is at most 100.
Unknown fields are rejected. Invalid input returns **422** with one entry per problem: its location
(for example `["body", "instances", 0, "ash"]`), type, message and the rejected value.

**Errors.** Every error is JSON with a `detail` field: 422 invalid input; 503 no model loaded (the
API stays up, reports why on `/health`, and retries the load at most every 30 seconds, see
[Loading the model reliably](#loading-the-model-reliably)); 500 an unexpected failure, logged with its
traceback but not returned to the client.

In Swagger UI, open an endpoint, select **Try it out**, pick an example (one sample, a batch with one
wine of each class, or an invalid sample) and select **Execute**.

## Monitoring (Evidently)

```powershell
python scripts/run_monitoring.py                        # the API's prediction log, last 7 days
python scripts/run_monitoring.py --days 1               # a shorter window
python scripts/run_monitoring.py --current batch.csv    # a CSV, Parquet or JSON Lines file instead
```

Monitoring compares the data the model receives, and what it predicts, with the data it was
trained on. Each run writes Evidently HTML reports and a summary, and its exit code says whether
something needs attention.

**Incoming data.** The API appends every sample it predicts to
`data/monitoring/predictions/predictions-YYYY-MM-DD.jsonl`, one file per UTC day. Each record holds
the time, the request ID (also returned by `/predict`), the model name, version and alias, the 13
inputs, the predicted class and the class probabilities. Requests rejected with 422 are not logged.
If the log can't be written, the API logs a warning and still returns the prediction. To switch the
log off, set `monitoring.log_predictions: false`. A file passed with `--current` needs the 13
feature columns; `prediction`, `confidence`, `model_version` and `timestamp` columns are optional,
so the output of `scripts/predict.py` works. If the file has no `prediction` column, the rows are
scored with the pipeline's model.

**Reference.** The training split of the validated raw data (the 142 rows that preprocessing
recorded), with the predictions of the pipeline's model (`artifacts/models/model.joblib`) on those
rows. If the training data or the model is missing or has changed, the run stops with an error.
Run `dvc repro` first.

| Report | What it compares with the reference | Alert |
|---|---|---|
| `data_quality.html` | Statistics of every feature (Evidently `DataSummaryPreset`). Data-contract tests: per column, the share of missing or unusable values and the share of values outside the schema's bounds must be at most `max_invalid_share`; at least `min_rows` rows. | `data_quality`: more than `max_invalid_share` (5 %) of the records break the contract |
| `data_drift.html` | The distribution of each feature (`DataDriftPreset`: Kolmogorov-Smirnov test up to 1000 rows, Wasserstein distance above) | `data_drift`: at least `drift_share_threshold` (half) of the 13 features drifted |
| `prediction_drift.html` | The predicted class mix (chi-square test) and the model's confidence, meaning the probability of the predicted class (Kolmogorov-Smirnov) | `prediction_drift`: either one drifted |

**Missing or invalid data.** Bad values never stop a run. Each row is checked against
`configs/schemas/wine.yaml`. A value is invalid if it is missing, not a number, infinite or out of
bounds. A prediction is invalid if it isn't one of the model's classes, and a confidence if it is
outside [0, 1]. Log lines that are not valid JSON are counted as unreadable. Problems are counted
per column. The invalid rows are saved to `invalid_rows.csv` exactly as they were read, with the
reason for each. Drift is measured on the valid rows only.

| Status | Exit code | When |
|---|---|---|
| `ok` | 0 | No alert |
| `alert` | 1 | Data drift, prediction drift or data quality below the contract (`alerts` names which) |
| `insufficient_data` | 2 | Fewer than `min_rows` (30) valid rows. The drift tests would be unreliable, so they are skipped; the quality report is still written. |
| `no_data` | 2 | The log is empty, or nothing was logged in the window |
| `error` | 2 | The input file is missing or unreadable, it lacks feature columns, or the reference is unusable |

**Output.** Each run writes a folder `artifacts/reports/monitoring/<UTC time>/` with
`data_quality.html`, `data_drift.html`, `prediction_drift.html` (open them in a browser),
`summary.json`, `summary.md` and, when there are invalid rows, `invalid_rows.csv`.
Next to these folders, `latest.json` holds the last summary and `history.jsonl` gets one line per
run. Each run writes about 12 MB of HTML, because Evidently embeds its JavaScript. Only the newest
`keep_runs` (30) folders are kept.

Settings are in the `monitoring` section of `configs/config.yaml`: `drift_share_threshold`,
`window_days`, `min_rows`, `max_invalid_share`, `keep_runs` and `log_predictions`. To monitor on a
schedule, run the script from Task Scheduler or cron and treat exit code 1 as an alert. The summary
notes when the API serves a different registered version from the pipeline's model. Their
predictions on the training data differ only if the two models do.

## Containers (Docker Compose, optional legacy)

**Docker is not required.** `scripts/start_mlops.ps1` runs the same services natively, and CI runs
without Docker. These files are kept as an optional setup for hosts that have Docker; they are not
part of the verified workflow. `docker-compose.yml` runs the whole stack on a Docker host. This
Windows Server 2019 machine can't run Linux containers itself; [docs/setup.md](docs/setup.md#docker-optional-legacy-configuration)
lists hosts that can.

```bash
cp .env.example .env                                   # set POSTGRES_PASSWORD (letters and digits)
docker compose up -d --build                           # postgres -> mlflow -> api
docker compose --profile train run --rm trainer        # first time: train and promote a champion
docker compose ps                                      # all three "healthy" (the api within ~30 s of training)
python scripts/check_services.py                       # PostgreSQL, MLflow, API health + predictions
```

| Service | Image | Does | Health check | Storage |
|---|---|---|---|---|
| `postgres` | `postgres:17` | MLflow's backend store: experiments, runs, model registry | `pg_isready` | `postgres_data` |
| `mlflow` | `mlops-mlflow:3.18.1` ([docker/mlflow](docker/mlflow/Dockerfile)) | Tracking server and model registry; stores and serves artifacts | `GET /health` | `mlflow_artifacts` |
| `api` | `mlops-api:0.1.0` ([docker/api](docker/api/Dockerfile)) | Serves the champion: `/health`, `/model-info`, `/predict`, `/docs` | `GET /health` is 200, so a model is loaded | `app_logs`, `prediction_logs` |
| `trainer` | `mlops-api:0.1.0` | On request (`--profile train`): ingest, preprocess, train, register, promote if better | none (a job) | `training_data`, `training_artifacts`, `app_logs` |

How the services work together:

- **Start order.** Each service starts only when the one it needs is healthy: postgres, then
  mlflow, then the api.
- **Networks.** `database` connects postgres and mlflow; `mlflow` connects mlflow, api and trainer.
  The API can't reach the database; it talks only to MLflow, at `http://mlflow:5000`.
- **MLflow host check.** MLflow rejects requests whose `Host` header is not on its list, to protect
  against DNS rebinding. The compose file adds `mlflow:5000` to its defaults (localhost and private
  IP addresses), so the other containers are accepted.
- **First start.** Until a champion exists, the API returns 503 on `/health` and its container is
  "unhealthy". After the trainer promotes a model, the API's next health check loads it, within
  about 30 seconds and without a restart. After a later promotion, run `docker compose restart api`.
- **Ports.** Ports are published on `DOCKER_PUBLISH_ADDRESS`, which is 127.0.0.1 (this host only)
  by default. Set it to `0.0.0.0` to reach the stack from other machines, on a trusted network:
  MLflow has no login.

**Environment.** Compose reads `.env` for the database credentials, ports and worker counts.
`API_WORKERS` and `DOCKER_PUBLISH_ADDRESS` are used only by Compose; in `.env.example` they are
commented out, so uncomment them to change their defaults. The
containers do not get `.env`'s URLs, which point at this machine; Compose sets
`MLFLOW_TRACKING_URI=http://mlflow:5000` for them instead. The database password reaches only the
postgres and mlflow containers, and never a command line.

**Images.**
- **API image:** two build stages. The dependencies are installed in a virtual environment, which
  the slim runtime image then copies.
- **Dependencies:** only what the API and the training scripts import, at the versions in
  `requirements.txt`. It uses `mlflow-skinny`, the client without the server, so it has no DVC,
  Evidently, pytest or database driver.
- **User:** both images run as a non-root user. In the API image the code is read-only to that user.
- **Build context:** `.dockerignore` sends Docker only `api/`, `src/`, `configs/`, `scripts/` and
  the image's requirements file. `.env`, data, models and `.git` never reach a build.
- **No model inside:** the API loads the champion from MLflow when it starts.

**Monitoring.** The API container writes its prediction log to the `prediction_logs` volume.
Evidently is not in the image, so monitoring runs on a machine with the project and its pipeline
outputs. Copy the log there first:
`docker compose cp api:/app/data/monitoring/predictions data/monitoring/`, then run
`python scripts/run_monitoring.py`.

Stop with `docker compose down`. Add `-v` to also delete the volumes: the database, artifacts,
training data, logs and the prediction log.

## Pipeline and data versioning (DVC)

DVC runs ingestion, preprocessing and training as one pipeline. It versions everything they
produce: the raw and processed datasets, the fitted preprocessor, the model and the reports.

```powershell
dvc repro            # run whatever is out of date: ingest -> preprocess -> train
dvc status           # what changed since the last run
dvc metrics show     # headline scores of the current model
dvc push             # copy data and models to the remote
dvc pull             # get them back (for example after cloning the repository)
dvc dag              # stage graph
```

Run DVC from the project root in a terminal where `.venv` is active (VS Code terminals activate it).
DVC starts each stage with `python`, which must be the venv interpreter. The train stage logs to
MLflow and registers a new `candidate` version, so start the tracking server first. Promotion is
not a pipeline stage: it changes the registry rather than producing files, so it stays an explicit
`python scripts/model_registry.py promote` after `dvc repro`.

| Stage | Runs | Depends on | Parameters from `configs/config.yaml` | Outputs |
|---|---|---|---|---|
| `ingest` | `run_ingestion.py` | schema, ingestion code | `data` | `data/raw/wine.csv`, validation report |
| `preprocess` | `run_preprocessing.py` | raw data and its validation report, preprocessing code | `data.dataset_name`, `data.target_column`, `preprocessing` | `data/processed/` (train, test, preprocessing config), `preprocessor.joblib` |
| `train` | `run_training.py` | processed data and preprocessor, training code | `data.dataset_name`, `training` | `model.joblib`, `metrics.json`, `model_comparison.md`, `mlflow_run.json`; metrics file `scores.json` |

How it behaves:

- **One configuration file.** The pipeline parameters are the settings in `configs/config.yaml`
  that the code already reads; there is no separate `params.yaml`. Only the keys listed in
  `dvc.yaml` count, so changing the `mlflow`, `api` or `logging` settings reruns nothing.
- **Only what changed reruns.** A `training` change reruns `train` only. A `preprocessing` change
  reruns `preprocess`, and `train` follows if the processed data changes.
- **Earlier results come back without recomputing.** When settings return to values that were
  run before, `dvc repro` restores those outputs from DVC's run cache in seconds.
- **Edited or deleted outputs can be restored.** `dvc status` reports them, `dvc checkout --force`
  restores them from the cache and `dvc pull` from the remote.
- **The run record travels with the model.** `mlflow_run.json` is versioned with `model.joblib`, so
  restoring an older model also restores the MLflow run and registry version that produced it.
- **To run without the tracking server,** set `mlflow.enabled: false` (not a tracked parameter).

| File | Purpose | In Git |
|---|---|---|
| `dvc.yaml` | Stages: command, dependencies, parameters, outputs | yes |
| `dvc.lock` | Hashes of every dependency, parameter value and output of the last run: the version of the data and model | yes |
| `.dvc/config` | Shared settings: anonymous analytics off (no machine-specific values) | yes |
| `.dvc/config.local` | This machine's settings: the default remote `localstorage` and its folder | no |
| `.dvc/cache/` | Every output version, stored by content hash | no |
| `%LOCALAPPDATA%\mlops-dvc-remote` | The local remote: a copy of the cache outside the project | no |

**Recording versions in Git.** The project folder is a Git repository with nothing committed yet. A
data and model version becomes part of history when `dvc.lock` is committed together with the code
and configuration that produced it:

```powershell
git add .
git commit -m "Wine pipeline: first versioned data and model"
dvc push
```

After that, `git checkout <commit>` followed by `dvc checkout` brings back that commit's exact data
and model. `dvc params diff`, `dvc metrics diff` and `dvc exp run` compare against commits, so they
need this first commit.

On a fresh clone, or another machine, add the remote to the untracked local config first:
`dvc remote add --local --default localstorage "$env:LOCALAPPDATA\mlops-dvc-remote"` (any folder
works, for example `D:\path\to\storage`). Then `dvc pull` restores the data and models.

**Same bytes on every operating system.** The pipeline writes CSV files as UTF-8 with LF line endings
(`\n`, also on Windows), in the column order of the data and without the index, and the JSON and
Markdown reports with LF too. The CSV files are read back with an exact float parser, so training sees
exactly the values preprocessing wrote. The hashes in `dvc.lock` therefore do not depend on the
machine, and CI checks on Linux and on Windows that the regenerated datasets have exactly the MD5
values in `dvc.lock`.

## Testing

```powershell
python -m pytest
```

The tests never reach the real tracking server, API or database; each test builds what it needs
in a temporary folder. The same tests run in CI, see below.

## Continuous integration and delivery (GitHub Actions)

[.github/workflows/ci.yml](.github/workflows/ci.yml) verifies every change on GitHub's hosted runners
and packages a versioned release. It needs **no Docker, no self-hosted runner and no secrets**. It uses
only GitHub's own actions (`checkout`, `setup-python`, `upload-artifact`) and runs plain Python and
PowerShell commands (PowerShell 7, on Linux and Windows alike).

**When it runs.** On every push and pull request to `main`, and on demand (**Actions > CI > Run
workflow**). A newer push to a pull request cancels the run still going for the older one.

| Job | Runs on | Does |
|---|---|---|
| **Verify** | Ubuntu 24.04 and Windows Server 2025 | Installs `requirements.txt` with `constraints.txt` (the exact verified versions) and the package; `scripts/verify_env.py`; `pip check`; compiles every Python file; Ruff; the **complete** pytest suite, with a summary table and an annotation per failure |
| **Pipeline** | Ubuntu 24.04 and Windows Server 2025 | Ingest and validate; preprocess; checks that the regenerated datasets have exactly the MD5 values in `dvc.lock`; train without an MLflow server; quality gate (test F1 at least 0.90); monitoring on the whole dataset |
| **Release package** | Ubuntu 24.04, after both jobs above passed | Builds the release ZIP with `scripts/build_release.py`, checks its SHA-256 and manifest, and uploads it as a workflow artifact |
| **CI result** | Ubuntu 24.04 | Passes only if every job above passed. Make it the required status check for `main` |

**The release (CD).** The workflow prepares a versioned artifact. It does not deploy, because the
project has no production target.

- **Name:** `end-to-end-mlops-<version>+ci.<run number>.<commit>.zip`. The version comes from
  `src/mlops_core/__init__.py`.
- **Contents:** every file under version control, plus `RELEASE.json` (version, build, commit and the
  SHA-256 of every file). Next to it is a `.sha256` file.
- **Never included:** `.env`, `.dvc/config.local`, data, models, logs and the virtual environment.
  The build refuses to run if a secret-looking file is among the files.
- **Reproducible:** the same files always give a byte-identical ZIP.
- **Download:** from the run's page (**Artifacts**), kept for 90 days.

Data and models are not in the ZIP: get them with `dvc pull` (from your remote) or rebuild them with
`dvc repro`. To build the same ZIP locally, run `python scripts/build_release.py`, which writes it to
`dist/`.

**How failures are reported.** Each job and operating system shows as its own check. Ruff findings
and failed tests are annotated on the lines concerned, and the run summary lists every failure. The
quality gate and the DVC check print a titled error (for example "Model quality gate: ... below the
minimum 0.90"). The JUnit reports and the pipeline's reports and logs are kept for 14 days.

**The same checks locally:**

```powershell
python scripts/verify_env.py
python -m pip check
python -m compileall -q api scripts src tests .github/scripts
python -m pytest                                 # tests/test_ci.py and test_release.py also check the workflow
python scripts/build_release.py
```

Ruff (`requirements-dev.txt`) runs in CI. `constraints.txt` pins every package, including indirect
dependencies, to the versions verified on the development machine. After changing
`requirements.txt`, regenerate it as its header describes; `tests/test_ci.py` fails until the two
agree.

**Verified on GitHub.** The first run in <https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD/actions> (run 1, 2026-12-16, commit `61afb92`)
passed all six jobs: verify and pipeline on Ubuntu 24.04 and Windows Server 2025, the release package
and the CI result, and it uploaded the release ZIP with its SHA-256. Notices at the top of each run
page show the test counts per runner, the data check, the quality gate and the release checksum.
Locally, `tests/test_ci.py` checks the workflow's structure and the PowerShell syntax of every step,
and `tests/test_release.py` runs the release and result steps. Actions minutes are free for public
repositories; on private ones, Windows runners use them twice as fast as Linux runners.

## Troubleshooting

The messages below are what the project prints. Most commands also write a log file in `logs/`.

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'mlops_core'` | The virtual environment is not active in this terminal, or the package is not installed | `.\.venv\Scripts\Activate.ps1`, then `python -m pip install --no-deps -e .` if it persists |
| `dvc repro` fails in the train stage: `Invalid parameter 'alpha' for estimator LogisticRegression` | DVC started a `python` outside the virtual environment, with an older scikit-learn (the project needs 1.10) | Activate `.venv` in the terminal that runs DVC. `(Get-Command python).Source` must point into `.venv`; `python scripts/verify_env.py` lists the versions |
| `MLflow tracking server is not reachable at http://127.0.0.1:5000 (...)` | The tracking server is not running | Start it: `.\scripts\start_mlops.ps1 -SkipApi` (or `python scripts/start_mlflow_server.py`). To train without it, set `mlflow.enabled: false` in `configs/config.yaml` or run `python scripts/run_training.py --no-mlflow` |
| `start_mlflow_server.py`: `Error: PostgreSQL is not reachable (connection failed: ...). Start it first: ...`; `check_services.py`: `FAIL  PostgreSQL  localhost:5432/mlflow: connection failed: ...` | PostgreSQL is stopped, for example after a reboot | `.\scripts\start_mlops.ps1` starts it (or `.\scripts\local_postgres.ps1 start`) |
| `start_mlops.ps1 cannot be loaded because running scripts is disabled on this system` (or `... is not digitally signed`) | PowerShell's execution policy blocks scripts; files extracted from a downloaded ZIP count as downloaded | `powershell -ExecutionPolicy Bypass -File .\scripts\start_mlops.ps1`, or once for an extracted release: `Get-ChildItem -Recurse -Filter *.ps1 \| Unblock-File` |
| `start_mlops.ps1`: `Virtual environment not found` or `.env not found` | Installation is not finished | Follow [Installation](#installation): create `.venv`, then `Copy-Item .env.example .env` and set `POSTGRES_PASSWORD` |
| `start_mlops.ps1`: `Configuration problem ...: POSTGRES_PASSWORD is not set` or `MLFLOW_WORKERS must be a whole number` | A value in `.env` is missing or invalid | Fix the value named in the message |
| `start_mlops.ps1`: `Port 8080 is in use by PID ... which is not the API ... Nothing was stopped.` | Another program uses the port | Stop that program, or choose another port (`API_PORT`, `MLFLOW_PORT`) in `.env`. Do not use 8000 or 8051: another application on this machine uses them |
| `start_mlops.ps1`: `... did not become healthy within 180 s` or `... exited with code ...` | The service failed while starting; the end of its log is shown above the message | Read `logs\services\<name>.err.log`. A slow machine may need `-TimeoutSeconds 300` |
| `start_mlops.ps1` ends with exit code 2: `the API is running but has no model loaded` | No champion yet, or MLflow was not reachable while the API started | Promote one (`python scripts/model_registry.py promote`). The API retries on a later request, at most every 30 s, without a restart |
| The API's `/health` returns 503 with `"status": "unavailable"` and a `detail` | No champion is promoted yet, or MLflow is unreachable | Promote one (`python scripts/model_registry.py promote`) or start MLflow. The API retries loading on a later request, without a restart |
| `api.err.log`: `Model load attempt 1 of 3 failed: ... Retrying in 2.0 s` | MLflow was unreachable or a download failed; the API retries | Nothing, if a later attempt succeeds. If all fail, check that MLflow runs (`python scripts/check_services.py --skip-api`) |
| `/health` detail: `Model failed its self-check: ...` | The champion loads but does not return valid predictions | Promote a working version (`python scripts/model_registry.py promote --version <n> --force`) and restart the API |
| `api.err.log`: `Discarding cached wine-classifier version N: files differ from the manifest` | A file in `artifacts/model_cache/` was changed or damaged | Nothing: the version is downloaded again. The whole cache can be deleted at any time |
| `python -m api.main` does not start: `error while attempting to bind on address ('127.0.0.1', 8080)` | Another process uses the port, for example an API started by `start_mlops.ps1` | Stop the other instance (`.\scripts\stop_mlops.ps1`), or set `API_PORT` in `.env` |
| The API serves an older version after a promotion | The API loads the champion once, at startup | `.\scripts\stop_mlops.ps1 -KeepPostgres; .\scripts\start_mlops.ps1` (or Ctrl+C and `python -m api.main`) |
| `UnicodeEncodeError: 'charmap' codec can't encode character` from another Python tool when its output is redirected | Windows encodes redirected output as cp1252. The project's own commands handle this | Set `$env:PYTHONUTF8 = "1"` before running that tool |
| MLflow warns `Retrying (Retry(...)) after connection broken by 'ReadTimeoutError(...)'` | The tracking server is slow to answer, usually because memory is low; MLflow retries on its own | Nothing, if the command then succeeds. Otherwise free memory, or lower `MLFLOW_WORKERS` in `.env` (default 2) and restart MLflow |
| A run stays "Running" in the MLflow UI | The process was stopped before MLflow could end the run | It does not affect later runs. To close it: `$env:PYTHONUTF8 = "1"; python -c "from mlflow import MlflowClient; MlflowClient('http://127.0.0.1:5000').set_terminated('<run id>', 'FAILED')"` (the run id is in the run's page in the UI) |
| `dvc status` lists `changed deps` or `changed outs` | Code, data or parameters of a stage changed, or an output was edited | `dvc repro` to rebuild, or `dvc checkout --force` to restore the recorded outputs |
| `dvc push` / `dvc pull`: `no remote specified` | No remote is configured on this machine (it lives in the untracked `.dvc/config.local`) | `dvc remote add --local --default localstorage "$env:LOCALAPPDATA\mlops-dvc-remote"` |
| `git commit`: `Author identity unknown ... Please tell me who you are` | The repository requires an explicit identity (`user.useConfigOnly`), so Git does not publish one made up from your Windows account | `git config user.name "<your name>"` and `git config user.email "<your GitHub email or noreply address>"` |
| `run_monitoring.py` exits with 2: `Model not found: artifacts/models/model.joblib; run the training stage first` | The pipeline outputs that monitoring compares against are missing | `dvc pull`, or `dvc repro` |
| `run_monitoring.py` reports `insufficient_data` | Fewer valid rows than `monitoring.min_rows` (30) in the window, too few to judge drift | Send more predictions, widen the window (`--days 30`) or pass a file with `--current` |
| Optional Docker setup: `docker: command not found`, or Linux images do not run | No Docker engine, or a Windows host that cannot run Linux containers (Windows Server 2019) | Docker is not required: use `.\scripts\start_mlops.ps1`. For the containers, see [docs/setup.md](docs/setup.md#docker-optional-legacy-configuration) |
| Optional Docker setup: `docker compose ps` shows the api as `unhealthy` right after the first start | There is no champion yet | `docker compose --profile train run --rm trainer`; the API becomes healthy within about 30 seconds |

## End-to-end verification

The project was verified on the development machine (Windows Server 2019, Python 3.12.10, no Docker,
no administrator rights) on 2026-12-15:

| Step | What was checked | Result |
|---|---|---|
| Environment | `scripts/verify_env.py`: 17/17 packages at the pinned versions; `pip check`: no broken requirements; `compileall` on `api`, `scripts`, `src`, `tests`, `.github/scripts` | passed |
| Tests | `python -m pytest`: 393 passed, 0 failed, 0 skipped (about 6 minutes) | passed |
| Lint | Ruff is not installed here (CI runs it). A stand-in for its error rules found no problems in 93 files | passed (stand-in) |
| DVC pipeline | `dvc repro` after the switch to LF line endings: new hashes in `dvc.lock`, the same data values and predictions. `dvc status`: up to date. `dvc push`, then `dvc status --cloud`: cache and remote in sync. The remote is set in `.dvc/config.local` only | passed |
| MLflow and registry | PostgreSQL 17 and MLflow (2 workers) started by `start_mlops.ps1`; 8 registered versions, champion 5, all with test F1 0.971 | passed |
| Model load and prediction | `scripts/predict.py` loaded the champion from MLflow and scored all 178 rows (accuracy 0.994); every row records version 5 | passed |
| FastAPI | `scripts/check_services.py`: PostgreSQL, MLflow and the API are healthy, and the documented batch is predicted as 0, 1, 2 by version 5. Invalid input returns 422; each prediction is appended to the prediction log | passed |
| Model loading | A restart loads the cached model without downloading it. With MLflow stopped: the running API keeps predicting; a new API retries with backoff (2 s, then 4 s), then answers 503 instead of guessing, and recovers on its own once MLflow is back | passed |
| Monitoring | `run_monitoring.py` on the API's prediction log and on `data/raw/wine.csv`: status `ok` (exit 0) | passed |
| Native start and stop | Clean start in 36 s, also with its output captured by another program; a second start reuses the running services; stop ends the API, MLflow with its 8 child processes and PostgreSQL, leaving no process, record or open port. A failed start (timeout, port taken by another program, a service that exits at once) is cleaned up and reported. A recorded process id now used by another program is left alone | passed |
| Release ZIP | `scripts/build_release.py`: 122 project files plus `RELEASE.json`; two builds are byte-identical; the SHA-256 file matches; no `.env`, `.dvc/config.local`, data, models or logs inside | passed |
| GitHub Actions | Run 1 on GitHub (2026-12-16, commit `61afb92`): verify and pipeline passed on Ubuntu 24.04 and Windows Server 2025, then the release package and the CI result. The release artifact (ZIP and SHA-256) is kept 90 days. Locally, `tests/test_ci.py` and `tests/test_release.py` check the workflow | passed on GitHub |
| Deployment | There is no production target, so nothing is deployed. CI stops at the versioned release artifact | not applicable |
| Docker (optional legacy) | Not required. The Compose file and Dockerfiles are checked by the tests, but **no Docker engine is available, so the images were not built** | not verified on Docker |

Earlier checks (2026-12-14) that still apply: a forced `dvc repro` reproduced the processed data,
preprocessor, model and metrics byte for byte, and a clean copy of the Git files restored every output
with `dvc pull`. 10 kinds of invalid API input return 422 and are not logged. Monitoring raises a drift
alert for a shifted batch and a data-quality alert for a broken batch (exit 1), and an error for a
missing file (exit 2).

## Documentation

- [docs/architecture.md](docs/architecture.md): components and data flow
- [docs/setup.md](docs/setup.md): environment, native services (start and stop scripts), DVC, the API,
  monitoring, the optional Docker setup and CI/CD
