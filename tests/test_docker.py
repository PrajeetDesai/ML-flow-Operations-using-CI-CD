"""Docker setup: Compose services, health checks, networks, volumes, environment, images and build context.

Static checks (no Docker engine needed): they keep docker-compose.yml, the Dockerfiles, .dockerignore
and .env.example consistent with each other and with the code.
"""

import re
import sys

import pytest
import yaml
from mlflow.server.security_utils import get_default_allowed_hosts, is_allowed_host_header

from mlops_core.config import PROJECT_ROOT

COMPOSE_FILE = PROJECT_ROOT / "docker-compose.yml"
API_DOCKERFILE = PROJECT_ROOT / "docker" / "api" / "Dockerfile"
MLFLOW_DOCKERFILE = PROJECT_ROOT / "docker" / "mlflow" / "Dockerfile"
LONG_RUNNING = ("postgres", "mlflow", "api")


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def services(compose) -> dict:
    return compose["services"]


def pins(path) -> dict[str, str]:
    """name -> version of the `name==version` lines of a requirements file (extras dropped)."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)(\[[^\]]+\])?==([^\s;#]+)", line.strip())
        if match:
            result[match.group(1).lower()] = match.group(3)
    return result


def dockerignore_allows(path: str) -> bool:
    """Whether Docker sends ``path`` (relative, '/'-separated) to the build, per .dockerignore.

    Docker's rules: patterns match the path or any of its parent folders, '**' spans folders, and
    the last matching pattern wins ('!' re-includes).
    """
    allowed = True
    for raw in (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        pattern = line.lstrip("!").strip("/")
        regex = re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
        regex = regex.replace(r"\[", "[").replace(r"\]", "]")
        parts = path.split("/")
        if any(re.fullmatch(regex, "/".join(parts[:end])) for end in range(1, len(parts) + 1)):
            allowed = negate
    return allowed


# ---------------------------------------------------------------- services and start order


def test_stack_has_the_database_tracking_server_api_and_training_job(services):
    assert set(services) == {"postgres", "mlflow", "api", "trainer"}
    assert services["trainer"]["profiles"] == ["train"]  # runs only on request
    assert services["trainer"]["command"] == ["python", "scripts/train_and_promote.py"]


def test_each_service_waits_for_the_one_it_needs_to_be_healthy(services):
    assert services["mlflow"]["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    for name in ("api", "trainer"):
        assert services[name]["depends_on"] == {"mlflow": {"condition": "service_healthy"}}


def test_long_running_services_have_health_checks_and_restart(services):
    for name in LONG_RUNNING:
        healthcheck = services[name]["healthcheck"]
        assert healthcheck["test"] and healthcheck["interval"] and healthcheck["retries"], name
        assert services[name]["restart"] == "unless-stopped", name
    assert "pg_isready" in services["postgres"]["healthcheck"]["test"][1]
    assert "http://localhost:5000/health" in services["mlflow"]["healthcheck"]["test"][-1]
    assert "http://127.0.0.1:8080/health" in services["api"]["healthcheck"]["test"][-1]
    assert services["trainer"]["healthcheck"] == {"disable": True}  # a job, not a server
    for dockerfile in (API_DOCKERFILE, MLFLOW_DOCKERFILE):
        assert "HEALTHCHECK" in dockerfile.read_text(encoding="utf-8")


# ---------------------------------------------------------------- communication


def test_networks_keep_the_database_behind_mlflow(compose, services):
    assert set(compose["networks"]) == {"database", "mlflow"}
    assert services["postgres"]["networks"] == ["database"]
    assert set(services["mlflow"]["networks"]) == {"database", "mlflow"}
    assert services["api"]["networks"] == services["trainer"]["networks"] == ["mlflow"]


def test_containers_reach_mlflow_and_postgres_by_service_name(services):
    for name in ("api", "trainer"):
        assert services[name]["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    backend = services["mlflow"]["environment"]["MLFLOW_BACKEND_STORE_URI"]
    assert backend.startswith("postgresql+psycopg://") and "@postgres:5432/" in backend


def test_mlflow_accepts_requests_from_the_other_containers(services):
    allowed = [host.strip() for host in services["mlflow"]["environment"]["MLFLOW_SERVER_ALLOWED_HOSTS"].split(",")]
    for host in ("mlflow:5000", "localhost:5000", "127.0.0.1:5000", "192.168.1.20:5000", "172.18.0.3:5000"):
        assert is_allowed_host_header(allowed, host), host
    assert not is_allowed_host_header(allowed, "attacker.example.com")
    # Why the setting is needed: MLflow's defaults reject the service name.
    assert not is_allowed_host_header(get_default_allowed_hosts(), "mlflow:5000")
    assert set(get_default_allowed_hosts()) - {"[::1]", "[[]::1]:*", "0.0.0.0", "0.0.0.0:*", "localhost",
                                               "127.0.0.1", "fc00:*", "fd00:*"} <= set(allowed)


def test_api_container_listens_where_the_port_mapping_and_health_check_expect():
    dockerfile = API_DOCKERFILE.read_text(encoding="utf-8")
    assert "UVICORN_HOST=0.0.0.0" in dockerfile and "UVICORN_PORT=8080" in dockerfile
    assert "EXPOSE 8080" in dockerfile
    assert '"api.main:create_app", "--factory"' in dockerfile


def test_published_ports_use_the_configured_address(services):
    expected = {"postgres": 5432, "mlflow": 5000, "api": 8080}
    for name, container_port in expected.items():
        [mapping] = services[name]["ports"]
        assert mapping.startswith("${DOCKER_PUBLISH_ADDRESS:-127.0.0.1}:"), name
        assert mapping.endswith(f":{container_port}"), name
    assert "ports" not in services["trainer"]


# ---------------------------------------------------------------- environment and storage


def test_secrets_come_only_from_the_environment(services):
    text = COMPOSE_FILE.read_text(encoding="utf-8")
    assert services["postgres"]["environment"]["POSTGRES_PASSWORD"].startswith("${POSTGRES_PASSWORD:?")
    assert "${POSTGRES_PASSWORD}" in services["mlflow"]["environment"]["MLFLOW_BACKEND_STORE_URI"]
    assert "env_file" not in text  # .env holds local URLs that are wrong inside containers
    assert not re.search(r"PASSWORD:\s*[A-Za-z0-9]", text)


def test_every_compose_variable_is_documented_in_env_example():
    referenced = set(re.findall(r"\$\{([A-Z_]+)", COMPOSE_FILE.read_text(encoding="utf-8")))
    documented = set(re.findall(r"^#?\s*([A-Z_]+)=", (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8"), re.M))
    assert referenced - documented == set()


def test_volumes_persist_the_database_artifacts_data_and_logs(compose, services):
    mounts = {
        name: {entry.split(":")[0]: entry.split(":")[1] for entry in service.get("volumes", [])}
        for name, service in services.items()
    }
    assert mounts["postgres"] == {"postgres_data": "/var/lib/postgresql/data"}
    assert mounts["mlflow"] == {"mlflow_artifacts": "/mlartifacts"}
    assert mounts["api"] == {"app_logs": "/app/logs", "prediction_logs": "/app/data/monitoring"}
    assert mounts["trainer"] == {
        "training_data": "/app/data", "training_artifacts": "/app/artifacts", "app_logs": "/app/logs"
    }
    used = {volume for service in mounts.values() for volume in service}
    assert used == set(compose["volumes"])


# ---------------------------------------------------------------- images


def test_image_requirements_use_the_project_versions():
    project = pins(PROJECT_ROOT / "requirements.txt")
    for image in ("api", "mlflow"):
        image_pins = pins(PROJECT_ROOT / "docker" / image / "requirements.txt")
        assert image_pins, image
        for name, version in image_pins.items():
            expected = project["mlflow"] if name == "mlflow-skinny" else project[name]
            assert version == expected, f"docker/{image}: {name}=={version}, requirements.txt has {expected}"
    api = pins(PROJECT_ROOT / "docker" / "api" / "requirements.txt")
    assert {"fastapi", "uvicorn", "scikit-learn", "mlflow-skinny", "skops"} <= set(api)
    assert not {"dvc", "evidently", "pytest", "psycopg", "mlflow"} & set(api)  # not needed at runtime


def test_api_image_contains_the_code_the_api_and_training_job_run(train_and_promote_script):
    dockerfile = API_DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", "")
    copies = re.findall(r"^COPY (?!--from)(.+?) (\S+)$", dockerfile, re.M)
    sources = [source for line, _ in copies for source in line.split()]
    for source in sources:
        assert (PROJECT_ROOT / source).exists(), source
        assert dockerignore_allows(source.rstrip("/")), f"{source} is excluded by .dockerignore"
    assert {"configs/", "src/", "api/"} <= set(sources)

    steps = {f"scripts/{script}" for _, script in train_and_promote_script.STEPS}
    assert steps | {"scripts/train_and_promote.py", "scripts/model_registry.py"} <= set(sources)


@pytest.mark.parametrize(
    "path",
    [".env", ".git/config", ".venv/Scripts/python.exe", "data/raw/wine.csv", "artifacts/models/model.joblib",
     "mlartifacts/1/model.skops", "logs/api.log", "dvc.lock", "tests/test_api.py",
     "src/mlops_core/__pycache__/config.cpython-312.pyc", "src/mlops_core.egg-info/PKG-INFO"],
)
def test_build_context_leaves_out_secrets_data_and_local_files(path):
    assert not dockerignore_allows(path)


@pytest.mark.parametrize(
    "path",
    ["api/main.py", "src/mlops_core/config.py", "configs/config.yaml", "configs/schemas/wine.yaml",
     "scripts/train_and_promote.py", "docker/api/requirements.txt"],
)
def test_build_context_includes_the_application(path):
    assert dockerignore_allows(path)


def test_containers_run_as_a_non_root_user():
    for dockerfile in (API_DOCKERFILE, MLFLOW_DOCKERFILE):
        lines = dockerfile.read_text(encoding="utf-8").splitlines()
        users = [line.split()[1] for line in lines if line.startswith("USER ")]
        assert users and users[-1] != "root", dockerfile


def test_api_volume_mount_points_are_writable_by_the_app_user(services, project_config):
    """Docker creates a missing mount point as root: each must exist in the image, owned by the app user."""
    text = API_DOCKERFILE.read_text(encoding="utf-8")
    created = re.search(r"mkdir -p ([^&\n]+)&& chown -R app:app ([^\n]+)", text)
    assert created, "the Dockerfile must create and chown the output folders"
    made = {f"/app/{folder}" for folder in created.group(1).split()}
    owned = {f"/app/{folder}" for folder in created.group(2).split()}
    for service in ("api", "trainer"):
        for entry in services[service]["volumes"]:
            target = entry.split(":")[1]
            assert any(target == path or target.startswith(path + "/") for path in owned), target
            assert any(path == target or path.startswith(target + "/") for path in made), target
    # the configured prediction log lies inside the api's prediction_logs volume
    log_dir = project_config.paths.prediction_log_dir.relative_to(PROJECT_ROOT).as_posix()
    assert log_dir.startswith("data/monitoring/")


# ---------------------------------------------------------------- the training job


@pytest.fixture(scope="module")
def train_and_promote_script():
    """scripts/train_and_promote.py, importable as train_and_promote_script."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_and_promote_script", PROJECT_ROOT / "scripts" / "train_and_promote.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_and_promote_script"] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["train_and_promote_script"]


@pytest.mark.parametrize(
    "codes, expected, scripts_run",
    [
        ({}, 0, 4),                                  # trained and promoted
        ({"model_registry.py": 1}, 0, 4),            # trained, champion kept: still a success
        ({"model_registry.py": 3}, 3, 4),            # tracking server unreachable at promotion
        ({"run_preprocessing.py": 2}, 2, 2),         # a failed stage stops the job
    ],
    ids=["promoted", "champion kept", "promotion error", "stage failure"],
)
def test_training_job_exit_codes(train_and_promote_script, monkeypatch, codes, expected, scripts_run):
    calls = []

    def fake_run(script, args):
        calls.append((script, list(args)))
        return codes.get(script, 0)

    monkeypatch.setattr(train_and_promote_script, "run_script", fake_run)
    assert train_and_promote_script.main(["--config", "custom.yaml"]) == expected
    assert len(calls) == scripts_run
    assert calls[0] == ("run_ingestion.py", ["--config", "custom.yaml"])
    if scripts_run == 4:
        assert calls[-1] == ("model_registry.py", ["--config", "custom.yaml", "promote"])
