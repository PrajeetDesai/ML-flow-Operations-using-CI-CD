# Setup

## Python environment

| Item | Version |
|---|---|
| Python | 3.12.10 (3.11 or 3.12 supported) |
| Virtual environment | `.venv` in the project root |
| Dependencies | `requirements.txt` (pinned and verified) |

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/verify_env.py
```

VS Code uses `.venv` through `.vscode/settings.json`. If it picked another interpreter, run
**Python: Select Interpreter** and choose `.venv\Scripts\python.exe`.

### Known dependency constraint

`pandas` is pinned to 2.3.x: Evidently 0.7.23 does not import on pandas 3.x. Lift the pin once a
newer Evidently release supports pandas 3.

## MLflow + PostgreSQL on this machine (no Docker)

This is the setup in use, and Docker is not needed for it. PostgreSQL 17 runs from EnterpriseDB's
official Windows binaries as a normal user process. It needs no admin rights, installs no Windows
service and makes no registry changes.

```powershell
Copy-Item .env.example .env              # once; set POSTGRES_PASSWORD (letters and digits)
.\scripts\local_postgres.ps1 setup       # once: download, verify signature, initdb, create the 'mlflow' DB
.\scripts\start_mlops.ps1                # PostgreSQL, MLflow and the API in the background
.\scripts\stop_mlops.ps1                 # stops what start_mlops.ps1 started
```

If PowerShell refuses to run the scripts ("running scripts is disabled on this system"), allow
local scripts for your own account once, which needs no administrator rights:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Or run them with
`powershell -ExecutionPolicy Bypass -File .\scripts\start_mlops.ps1`.

### What start_mlops.ps1 and stop_mlops.ps1 do

| Step | Behaviour |
|---|---|
| Checks first | `.venv\Scripts\python.exe` and `.env` exist; `scripts/service_settings.py` validates the settings (password set, ports, `MLFLOW_WORKERS`) without printing secrets |
| PostgreSQL | Used as it is if `POSTGRES_HOST:POSTGRES_PORT` already answers. Otherwise started with `local_postgres.ps1 start` (only for a local host), whose output goes to `logs\services\postgres.start.log` and is shown |
| MLflow, then the API | Started in a hidden window of their own with the project's `.venv` Python, then polled until `/health` answers (`-TimeoutSeconds`, default 180). They are started through ShellExecute and inherit no handles from the script, so the script's output can be captured by another program (Python, a CI system) without that program waiting until the services stop |
| No duplicates | A service whose recorded process is still running is reused. A port held by something that answers the health check is reused; a port held by anything else stops the script with the owner's PID, and nothing is stopped |
| Records | `.run\<service>.json`: PID, process start time, port and log paths. The start time guards against Windows reusing a PID for another program |
| Logs | `logs\services\<service>.out.log` and `.err.log`; the previous run's logs are kept as `.previous.log` |
| Failure | The script prints the end of the service's log, stops the process tree it started, removes its record and exits 1 |
| Exit code | 0 running, 1 failed, 2 the API runs but has no model yet (`/health` 503, for example no champion) |
| Stop | `stop_mlops.ps1` stops the API, then MLflow, then PostgreSQL if this script started it (`-KeepPostgres` leaves it running). It stops only recorded processes whose start time still matches, and it is safe to run twice |

`-SkipApi` starts only PostgreSQL and MLflow (for `dvc repro`). The scripts never use Docker, never
touch ports 8000 and 8051 and never stop a process they did not start.

To run a service in the foreground instead, in its own terminal with `.venv` active:
`python scripts/start_mlflow_server.py` and `python -m api.main`.

| Item | Value |
|---|---|
| Install folder | `%LOCALAPPDATA%\mlops-postgres` (`pgsql\` binaries, `data\` cluster, `postgres.log`) |
| Version | PostgreSQL 17.12 (`-Version` parameter of the script) |
| Listens on | `localhost:5432` only, password authentication (SCRAM-SHA-256) |
| Database / user | `POSTGRES_DB` / `POSTGRES_USER` from `.env` (both `mlflow`) |
| MLflow server | `127.0.0.1:5000`; artifacts in `<project>\mlartifacts`; `MLFLOW_WORKERS` workers (default 2) |

**After a reboot** nothing restarts by itself. Run `.\scripts\start_mlops.ps1` again; it removes
the records of processes that no longer exist.

Each MLflow worker uses about 250–300 MB. With little free memory, set `MLFLOW_WORKERS=1` in `.env`.

Other commands: `.\scripts\local_postgres.ps1 status` and `.\scripts\local_postgres.ps1 stop`. To
remove everything, stop the server and delete `%LOCALAPPDATA%\mlops-postgres`.

Security notes:

- `setup` keeps the download only if `postgres.exe` carries a valid EnterpriseDB Authenticode signature.
- The database password is read from `.env` and passed to initdb through a temporary file that is
  deleted afterwards.
- `start_mlflow_server.py` gives MLflow the connection string through the `MLFLOW_BACKEND_STORE_URI`
  environment variable, not the command line, so process listings never show the password. Its own
  output masks the password.
- The tracking server has no login. Keep the default `--host 127.0.0.1` unless the network is trusted.

Use `http://127.0.0.1:5000`, not `http://localhost:5000`, as `MLFLOW_TRACKING_URI`. On Windows,
`localhost` tries IPv6 `::1` first, and because the server listens on IPv4 only, every new connection
then waits about 2 seconds.

## DVC (pipeline and data versioning)

DVC 3.67.1 comes with `requirements.txt`. It works on top of Git, so the project folder is a Git
repository (`main` branch, nothing committed yet).

| Item | Value |
|---|---|
| Pipeline | `dvc.yaml`, last run recorded in `dvc.lock` |
| Cache | `.dvc\cache` (not in Git) |
| Shared settings | `.dvc/config` (in Git): only `core.analytics = false` |
| Default remote | `localstorage`, a folder on this machine, set in `.dvc/config.local` (not in Git, because the path is specific to this machine) |

Set up the remote once on each machine, with a folder of your choice:

```powershell
dvc remote add --local -d localstorage "$env:LOCALAPPDATA\mlops-dvc-remote"
dvc status --cloud        # "Cache and remote 'localstorage' are in sync." after dvc push
```

Run `dvc` with `.venv` active: the stages start `python`, and outside the venv that is the system
Python, which doesn't have the project installed. The train stage needs the MLflow server
(`.\scripts\start_mlops.ps1 -SkipApi`), unless `mlflow.enabled: false` is set.

After cloning the repository: create `.venv`, add the remote as above, then `dvc pull` to get the
data and models (or `dvc repro` to rebuild them).

**Same bytes on every operating system.** DVC compares MD5 hashes of the files' bytes, so a CSV
written with CRLF on Windows and LF on Linux would look like a change. The pipeline writes every
CSV, JSON and Markdown output as UTF-8 with LF line endings (`src/mlops_core/data/io.py`), and
reads CSVs with pandas' round-trip float parser so values are not altered by a read and write.
`tests/test_output_files.py` checks this, and CI compares the datasets it builds with the MD5s in
`dvc.lock` on Linux and Windows.

`.gitattributes` keeps LF line endings on checkout. DVC hashes the source files that stages depend
on, and Git for Windows' default (`core.autocrlf=true`) would otherwise check them out with CRLF,
which makes every stage look changed.

## The API (model serving)

```powershell
.\scripts\start_mlops.ps1   # starts it with MLflow; or, in the foreground: python -m api.main
```

| Item | Value |
|---|---|
| Address | `http://127.0.0.1:8080` (`api.host`/`api.port`, or `API_HOST`/`API_PORT`). Port 8000 belongs to another app on this machine |
| Documentation | `/docs` (Swagger UI), `/redoc`, `/openapi.json` |
| Needs | The MLflow server running and a `champion` version (`python scripts/model_registry.py promote`) |
| Log | `logs/api.log`; with `start_mlops.ps1` also `logs\services\api.out.log` and `api.err.log` |
| Model cache | `artifacts/model_cache/<model>/v<version>-<id>/` (`paths.model_cache_dir`) |

The Swagger UI page loads its JavaScript and CSS from `cdn.jsdelivr.net`, so the browser needs
internet access. The API itself does not.

**Loading the model.** The API downloads the champion's files from MLflow once and keeps them in
the model cache, with a SHA-256 hash of every file. A restart loads the cached copy, so it needs
MLflow only to look up which version is the champion. A damaged cache entry is downloaded again,
and an interrupted download leaves nothing behind. Before serving, the API checks that the model
predicts valid classes and probabilities for one example of each class.

This replaced a single download attempt on every start. That attempt timed out after 120 seconds
when MLflow, short of memory, stopped sending a model file halfway (the server had already answered
200 OK). Now each request has a 30-second limit, and a failed load is retried with exponential
backoff. Errors that retrying cannot fix (no champion, an incompatible or unreadable model) are not
retried. The settings are under `api.model_loading` in `configs/config.yaml`.

If the tracking server is down or there is no champion yet, the API still starts. `/health` returns
503 with the reason, `/predict` returns 503 instead of guessing, and the API loads the model on its
own once it can (checked at most every 30 seconds, on the next request). After promoting a new
champion, restart the API to serve it.

Every prediction is appended to `data/monitoring/predictions/` (one JSON Lines file per UTC day),
the input of monitoring.

## Monitoring (Evidently)

```powershell
python scripts/run_monitoring.py              # prediction log of the last 7 days
python scripts/run_monitoring.py --current new_batch.csv
```

| Item | Value |
|---|---|
| Needs | The pipeline outputs (`dvc repro`): validated raw data, `preprocessing_config.json`, `artifacts/models/model.joblib`. MLflow and the API do not need to be running |
| Input | The API's prediction log, or a CSV/Parquet/JSON Lines file with the 13 feature columns |
| Output | `artifacts/reports/monitoring/<UTC time>/` (HTML reports, `summary.json`, `summary.md`, `invalid_rows.csv`), `latest.json`, `history.jsonl` |
| Log | Console and `logs/monitoring.log` |
| Exit code | 0 ok, 1 alert (data drift, prediction drift, data quality), 2 no data, too few rows (`min_rows`) or an error |
| Run time | About 8 seconds here, mostly building the three reports |

The HTML reports work offline: Evidently embeds its JavaScript, so each run writes about 12 MB.
Only the newest `monitoring.keep_runs` run folders are kept.

To run it every day as your own user (no administrator rights needed):

```powershell
schtasks /Create /TN "mlops-monitoring" /SC DAILY /ST 06:00 /TR "cmd /c cd /d \"$PWD\" && .venv\Scripts\python.exe scripts\run_monitoring.py --days 1"
```

The task's result code in Task Scheduler is the exit code; 1 means look at the latest report.

## Docker (optional legacy configuration)

**Docker is not required.** The project runs natively with `start_mlops.ps1` (see above), and CI
runs without Docker. `docker-compose.yml` and `docker/` are kept as an optional configuration for a
machine that has Docker; nothing else depends on them. With Docker Compose, the whole stack
(PostgreSQL, MLflow, the API and the training job) runs in containers; see
[architecture.md, Infrastructure](architecture.md#infrastructure) for what each service does. `API_WORKERS` and
`DOCKER_PUBLISH_ADDRESS` in `.env` are used only here.

### Where the containers can run

The images are Linux images. **This machine cannot run them:**

- **No Docker Desktop.** It is supported only on Windows 10/11, and Windows Server 2019 has no
  WSL2. Docker Engine for Windows Server runs Windows containers only.
- **Hyper-V is not enabled.** A Linux VM needs it, and enabling it takes administrator rights and a
  reboot. The hardware supports it: virtualization is enabled in firmware and SLAT is available.
- **Memory is short.** Usually only about 1 GB of the 16 GB is free; VS Code, browsers and the HR app
  use the rest. The stack needs about 2 GB: PostgreSQL, two MLflow workers and two API workers.

A Docker host can be any of these:

1. **A Linux VM on this server.** An administrator enables the Hyper-V role (it needs a reboot),
   then you create an Ubuntu Server 24.04 VM with about 2 vCPU and 3–4 GB RAM, and install Docker
   Engine with the Compose plugin from Docker's apt repository. Free memory first.
2. **Another machine:** Windows 10/11 with Docker Desktop, a Linux machine, or a cloud VM. Copy the
   project there (or use VS Code Remote-SSH) and run the commands below.

### Running the stack

```bash
cp .env.example .env                                  # set POSTGRES_PASSWORD (letters and digits only)
docker compose up -d --build                          # postgres -> mlflow -> api
docker compose --profile train run --rm trainer       # first time: train and promote a champion
docker compose ps                                     # postgres, mlflow, api: "healthy"
```

The API container stays "unhealthy" (`/health` returns 503: no champion) until the trainer has
promoted a model. It then loads that model at its next health check, within about 30 seconds.

**Verify** from the Docker host, with `.venv` and the project's `.env`:

```bash
python scripts/check_services.py
```

It checks three things:

- **PostgreSQL:** it can log in and read MLflow's registry tables, and it reports the champion.
- **MLflow:** its `/health` answers.
- **API:** `/health` answers, and the documented batch example (one wine of each class) is
  predicted as classes 0, 1, 2 by the champion version recorded in PostgreSQL.

From another machine, publish the ports with `DOCKER_PUBLISH_ADDRESS=0.0.0.0` and set
`POSTGRES_HOST`, `MLFLOW_TRACKING_URI` and `--api-url http://<docker-host>:8080`.

Without Python on the host:

```bash
docker compose exec postgres psql -U mlflow -d mlflow -c "select name, alias, version from registered_model_aliases"
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/model-info
```

**Logs:** `docker compose logs -f api` (also in the `app_logs` volume as `api.log`).
**Update the model:** run the trainer again. If it promotes a new champion, run
`docker compose restart api` to serve it.
**Stop:** `docker compose down`. Add `-v` to also delete the volumes: the database, artifacts,
training data and logs.

### Notes

- **MLflow host check.** MLflow accepts only the `Host` headers in `MLFLOW_SERVER_ALLOWED_HOSTS`
  (set in `docker-compose.yml`): the service name `mlflow:5000`, localhost and private IP
  addresses. To open the UI through a host name, add the name there.
- **Image dependencies.** `docker/api/requirements.txt` and `docker/mlflow/requirements.txt` pin
  the same versions as `requirements.txt`; `tests/test_docker.py` checks this. Their own
  dependencies are resolved when the image is built.
- **What has been verified.** Docker has not run on this machine, so the images have not yet been
  built or started. `tests/test_docker.py` checks the Compose file, the Dockerfiles and
  `.dockerignore` without Docker. The API image's two commands were also run on this machine in a
  stand-in for the container:
  - the image's files only, selected through `.dockerignore` and the Dockerfile's `COPY` lines;
  - the image's packages only, with every other installed package hidden;
  - the container's environment variables;
  - a throwaway MLflow server with the compose host list in place of the `mlflow` service.

  The training job trained, registered and promoted a model. The API then served it: the health
  check passed, `/model-info` answered, and the example batch was predicted as 0, 1, 2. The API
  also wrote the batch to its prediction log in `data/monitoring/predictions/`, the folder the
  `prediction_logs` volume is mounted on, with Evidently absent as in the image. The first
  run on a Docker host still needs the "Running the stack" commands above.

## Continuous integration and delivery (GitHub Actions)

The workflow is `.github/workflows/ci.yml`; the README describes its jobs. It uses no Docker, no
self-hosted runner and nothing installed on this machine: GitHub runs it on its own hosted runners
once the project is in a GitHub repository. The project is published at <https://github.com/PrajeetDesai/ML-flow-Operations-using-CI-CD>
(remote `origin`, branch `main`).

**Commit identity.** This repository's local Git configuration sets the author to the GitHub user
name with GitHub's private noreply address, and `user.useConfigOnly=true` makes Git refuse to commit
in a clone where no identity is set, instead of making one up from the Windows account name and
computer name. For a new clone or another repository, choose the identity yourself; to keep your
email address private, use the `<id>+<username>@users.noreply.github.com` address shown under
GitHub's **Settings > Emails**.

```powershell
git config user.name "<name to show on GitHub>"
git config user.email "<your GitHub noreply address>"
git status                # check what will be committed; .gitignore keeps .env, .dvc/config.local,
git add .                 # .venv, data, models, logs, .run and the DVC cache out
git commit -m "Initial commit"
git remote add origin https://github.com/<you>/<repository>.git
git push -u origin main
```

Then, on GitHub:

1. Under **Actions**, the **CI** workflow starts for the push. Open a run to see each job, its
   summary page (test tables, training and monitoring reports) and its artifacts.
2. Under **Settings > Branches**, add a branch protection rule for `main`. Turn on **Require
   status checks to pass** and select **CI result**, so a pull request can't be merged while
   anything fails.

| Item | Value |
|---|---|
| Triggers | Push and pull request to `main`; **Run workflow** by hand (`workflow_dispatch`) |
| Jobs | `verify` and `pipeline` on `ubuntu-24.04` and `windows-2025`; then `release` on `ubuntu-24.04`; `ci-result` sums them up |
| Python | 3.12 (`actions/setup-python`), the same minor version as `.venv` |
| Actions used | `actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7` (Node.js 24), all maintained by GitHub; no third-party actions |
| Shell | PowerShell 7 (`pwsh`) on both operating systems |
| Permissions | `contents: read`; no secrets, no deployment |
| Release artifact | `end-to-end-mlops-<version>+ci.<run>.<commit>`: the release ZIP and its `.sha256`, kept 90 days |

What each job does:

- **verify:** installs `requirements.txt` with `-c constraints.txt`, the project and
  `requirements-dev.txt`; runs `scripts/verify_env.py`, `pip check`, `compileall` on all Python
  folders, Ruff and the complete pytest suite (JUnit summary on the run page).
- **pipeline:** ingestion, preprocessing, a check that the three datasets match the MD5s in
  `dvc.lock` byte for byte, training without MLflow, a quality gate on test F1 (at least 0.90) and
  monitoring. Its reports are uploaded as an artifact.
- **release (CD):** after both jobs pass on both systems, `scripts/build_release.py` builds a
  versioned ZIP from the files Git would commit, with `RELEASE.json` (version, commit, SHA-256 of
  every file). The job checks the checksum and that no secret file is inside, then uploads it. The
  ZIP excludes `.env`, `.dvc/config.local`, data, models and logs. There is no deployment target, so
  nothing is deployed: the artifact is ready for one.

Build the same ZIP locally with `python scripts/build_release.py` (written to `dist/`).

GitHub Actions minutes are free for public repositories. On a private repository, Windows runners
use the plan's minutes at twice the Linux rate.

**Changing dependencies.** CI installs `requirements.txt` with `-c constraints.txt`, so it tests the
same versions as this machine. After a change to `requirements.txt`, regenerate `constraints.txt`
as its header describes; `tests/test_ci.py` fails until the two agree. Ruff's version is in
`requirements-dev.txt`.

**Lint exceptions.** The only `per-file-ignores` in `pyproject.toml` are E402 in the two MLflow
modules, which set an environment variable before `import mlflow`. Files under
`src/mlops_core/models/` are DVC dependencies of the preprocess and train stages: a lint fix there
changes their hash, so the next `dvc repro` retrains and registers a new model version.

**What has been verified on this machine.** GitHub Actions, PowerShell 7, Ruff and Linux are not
available here, and nothing can be installed. So the workflow was checked in these ways instead:

- `tests/test_ci.py` checks:
  - triggers, permissions, runners, the Python version and that only GitHub's own actions are used;
  - that there is no Docker, no secret and no deployment step;
  - the order of the verification steps, and that the complete test suite runs with no selection;
  - that `compileall` covers every Python folder and that every install uses `constraints.txt`;
  - the scripts and output paths each job uses, and the `${{ }}` expression contexts;
  - that every `run` script parses as PowerShell;
  - the DVC data check, the quality gate and the JUnit summary script.
- `tests/test_release.py` builds the release ZIP and checks its contents, checksum and
  reproducibility, and that a secret file stops the build. It also runs the workflow's own release
  and `CI result` scripts under Windows PowerShell 5.1, with stand-ins for GitHub's variables,
  including a tampered ZIP that must fail.
- The pipeline job's commands, the DVC data check and the quality gate ran locally with the project
  config.
- A stand-in for Ruff's rule set (pyflakes and pycodestyle errors), built on Python's `ast` and
  `symtable`, reports no problems.

The first run on GitHub (run 1, 2026-12-16) then passed every job on GitHub's runners, on Linux
and Windows, under PowerShell 7 and with Ruff itself. It warned that the actions' Node.js 20 runtime
is deprecated, so the workflow now uses their Node.js 24 versions (v7).
