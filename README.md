# End-to-End MLOps Project

[![CI](https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD/actions/workflows/ci.yml/badge.svg)](https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD/actions/workflows/ci.yml)

## Project Overview


This project automates the full lifecycle of a machine learning model. It classifies wines into three
classes from 13 chemical measurements, using the UCI Wine dataset that ships with scikit-learn. Data is
versioned with DVC and experiments are tracked in MLflow. Models are promoted through a registry,
served by a REST API and monitored for drift. Every change is tested by GitHub Actions.

Everything runs natively on Windows with Python and PowerShell. Docker is not required.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 (3.11 or later) |
| Machine learning | scikit-learn, pandas, NumPy |
| Pipeline and data versioning | DVC |
| Experiment tracking and model registry | MLflow, with PostgreSQL 17 as its database |
| Model serving | FastAPI, Uvicorn |
| Monitoring | Evidently |
| Testing and code quality | pytest, Ruff |
| Automation | PowerShell scripts, GitHub Actions |

## How the Project Works

1. **Data ingestion:** loads the Wine dataset and saves it as `data/raw/wine.csv`.
2. **Data validation:** checks the data against the schema in `configs/schemas/wine.yaml` (columns,
   types, valid ranges) and writes a validation report.
3. **Preprocessing:** makes a stratified train/test split, checks for data leakage and fits the
   preprocessing pipeline on the training data only.
4. **Model training:** trains Logistic Regression and Random Forest, selects the better model by
   cross-validation and evaluates it on the test set.
5. **MLflow tracking:** logs parameters, metrics, reports and the model to the MLflow server.
6. **Model registry:** registers each trained model as a new version of `wine-classifier` with the
   alias `candidate`. The `promote` command makes it the `champion` only if it scores better.
7. **FastAPI deployment:** the API loads the champion model, serves predictions and logs each one.
8. **Monitoring:** Evidently compares new data with the training data and reports data quality,
   data drift and prediction drift.
9. **GitHub Actions CI/CD:** every push and pull request to `main` runs the tests and the pipeline,
   then builds a release ZIP.

Steps 1 to 6 form the DVC pipeline (`dvc.yaml`). `dvc repro` reruns only the stages whose code, data
or parameters have changed.

## Project Structure

```text
├── api/                    FastAPI application: /health, /model-info, /predict
├── configs/                config.yaml (all settings) and the data schema
├── src/mlops_core/         Core package: data, preprocessing, models, tracking, monitoring, pipelines
├── scripts/                Command-line tools, including start_mlops.ps1 and stop_mlops.ps1
├── tests/                  Automated tests (pytest)
├── docs/                   Architecture and detailed setup notes
├── .github/workflows/      ci.yml: the GitHub Actions workflow
├── docker/                 Optional container setup (not required)
├── dvc.yaml, dvc.lock      Pipeline stages and the recorded data versions
├── requirements.txt        Dependencies (constraints.txt pins every package version)
└── .env.example            Template for local settings, copied to .env
```

Generated files are not stored in Git: `data/`, `artifacts/` (models, reports) and `logs/`.

## Installation

You need Windows, Python 3.12, Git and VS Code with the Python extension. Administrator rights are
not needed.

```powershell
git clone https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD.git
cd ML-flow-Operations-using-CI-CD
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints.txt
python -m pip install --no-deps -e .
python scripts/verify_env.py
Copy-Item .env.example .env
```

Open `.env` and set `POSTGRES_PASSWORD` (letters and digits). Then set up the local PostgreSQL
database once. This downloads PostgreSQL 17 into `%LOCALAPPDATA%\mlops-postgres` and creates the
MLflow database:

```powershell
.\scripts\local_postgres.ps1 setup
```

- If PowerShell blocks scripts, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- In VS Code, open the project folder, run **Python: Select Interpreter** and choose
  `.venv\Scripts\python.exe`.

## How to Run

Run these commands from the project folder, in this order:

```powershell
.\.venv\Scripts\Activate.ps1                        # 1. Activate the environment
.\scripts\start_mlops.ps1 -SkipApi                  # 2. Start PostgreSQL and MLflow
dvc repro                                           # 3. Run the pipeline: ingest, validate, preprocess, train, register
python scripts/model_registry.py promote            # 4. Promote the new model to champion if it is better
.\scripts\start_mlops.ps1                           # 5. Start the API (serves the champion model)
python scripts/check_services.py                    # 6. Check PostgreSQL, MLflow and the API
python scripts/run_monitoring.py --current data/raw/wine.csv   # 7. Create a monitoring report
.\scripts\stop_mlops.ps1                            # 8. Stop all services
```

- Step 5 reuses the PostgreSQL and MLflow processes that are already running.
- To monitor the API's own predictions instead of a file, run `python scripts/run_monitoring.py`.
  It needs at least 30 predictions from the last 7 days.
- Monitoring reports are saved in `artifacts/reports/monitoring/`.
- To list all model versions, run `python scripts/model_registry.py list`.
- If a new champion is promoted while the API is running, restart the services so the API serves it:
  run `.\scripts\stop_mlops.ps1 -KeepPostgres`, then `.\scripts\start_mlops.ps1`.

## Access the Application

| Service | URL |
|---|---|
| MLflow dashboard (experiments, runs, model registry) | http://127.0.0.1:5000 |
| FastAPI documentation (Swagger UI) | http://127.0.0.1:8080/docs |
| API health check | http://127.0.0.1:8080/health |

The API uses port 8080 (`API_PORT` in `.env`). In the Swagger UI, open `POST /predict` and choose
**Try it out** to send the example wines. Each response includes the predicted class, the class
probabilities and the model version that made the prediction.

## Testing

```powershell
python -m pytest                          # Run the complete test suite
python -m pytest tests/test_api.py -q     # Run one test file
```

The tests do not need the services to be running. Each test builds what it needs in a temporary
folder and never touches the real MLflow server, database or API. To lint the code as CI does, run
`python -m pip install -r requirements-dev.txt`, then `ruff check .`.

## CI/CD

The workflow in `.github/workflows/ci.yml` runs on GitHub-hosted runners for every push and pull
request to `main`. It uses no Docker and no secrets.

| Job | What it does |
|---|---|
| Verify (Ubuntu and Windows) | Installs the pinned dependencies, checks the environment, compiles the code, runs Ruff and the complete test suite |
| Pipeline (Ubuntu and Windows) | Runs ingestion and preprocessing, confirms the data matches `dvc.lock`, trains the model, requires a test F1 of at least 0.90, runs monitoring |
| Release package | Builds a versioned release ZIP with a SHA-256 checksum and keeps it as a workflow artifact for 90 days |
| CI result | Gives one overall pass or fail result |

Results and release artifacts are on the repository's
[Actions](https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD/actions) page.

## Author

**Prajeet Desai** · GitHub: [@PrajeetDesai](https://github.com/PrajeetDesai)
