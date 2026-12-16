"""dvc.yaml must match what the stages really read, import and write, or `dvc repro` reproduces the wrong thing."""

import configparser
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from mlops_core.config import PROJECT_ROOT, DataConfig, PreprocessingConfig, TrainingConfig
from mlops_core.pipelines.preprocessing import processed_paths
from mlops_core.pipelines.training import training_paths
from mlops_core.utils.paths import display_path

# Raised inside DVC 3.67's own code (its path trie), not by anything this project does.
pytestmark = pytest.mark.filterwarnings("ignore:_NoneStep.value will soon raise:DeprecationWarning")

PARAMS_FILE = "configs/config.yaml"
# stage -> (entry script, pipeline module it runs)
STAGES = {
    "ingest": ("scripts/run_ingestion.py", "mlops_core.pipelines.data_ingestion"),
    "preprocess": ("scripts/run_preprocessing.py", "mlops_core.pipelines.preprocessing"),
    "train": ("scripts/run_training.py", "mlops_core.pipelines.training"),
}
# Imported by the stages but deliberately not dependencies (explained at the top of dvc.yaml).
NOT_DEPENDENCIES = (
    "src/mlops_core/config.py",
    "src/mlops_core/utils/",
    "src/mlops_core/tracking/",
    "src/mlops_core/pipelines/__init__.py",
)


@pytest.fixture(scope="module")
def stages() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


@pytest.fixture(scope="module")
def raw_params() -> dict:
    return yaml.safe_load((PROJECT_ROOT / PARAMS_FILE).read_text(encoding="utf-8"))


def paths_of(stage: dict, key: str) -> list[str]:
    """Paths of a deps/outs/metrics list (entries may be plain strings or {path: options})."""
    return [entry if isinstance(entry, str) else next(iter(entry)) for entry in stage.get(key, [])]


def outputs_of(stage: dict) -> set[str]:
    return set(paths_of(stage, "outs")) | set(paths_of(stage, "metrics"))


def tracked_keys(stage: dict) -> list[str]:
    keys = []
    for entry in stage.get("params", []):
        assert isinstance(entry, dict) and list(entry) == [PARAMS_FILE], f"params must come from {PARAMS_FILE}"
        keys.extend(entry[PARAMS_FILE])
    return keys


def test_dvc_runs_the_stages_in_order():
    from dvc.repo import Repo

    with Repo(str(PROJECT_ROOT)) as repo:
        names = [stage.addressing for stage in repo.index.stages]
        edges = {(stage.addressing, upstream.addressing) for stage, upstream in repo.index.graph.edges}
    assert names == list(STAGES)
    assert edges == {("preprocess", "ingest"), ("train", "preprocess")}


def test_stages_run_their_script_with_the_tracked_config(stages):
    for name, (script, _) in STAGES.items():
        assert stages[name]["cmd"] == f"python {script} --config {PARAMS_FILE}"
        assert script in paths_of(stages[name], "deps")


def test_outputs_are_where_the_code_writes_them(stages, project_config):
    processed, trained = processed_paths(project_config), training_paths(project_config)
    report = project_config.validation_report_path
    expected = {
        "ingest": [project_config.raw_data_path, report, report.with_suffix(".md")],
        "preprocess": [processed.train, processed.test, processed.metadata, processed.preprocessor],
        "train": [trained.model, trained.metrics, trained.scores, trained.report, trained.mlflow_run],
    }
    for name, files in expected.items():
        assert outputs_of(stages[name]) == {display_path(path) for path in files}, name
    assert paths_of(stages["train"], "metrics") == [display_path(trained.scores)]


def test_data_dependencies_are_outputs_of_earlier_stages(stages):
    produced: set[str] = set()
    for name in STAGES:
        data_deps = {dep for dep in paths_of(stages[name], "deps") if dep.startswith(("data/", "artifacts/"))}
        assert data_deps <= produced, f"{name} reads {data_deps - produced}, which no earlier stage writes"
        produced |= outputs_of(stages[name])

    # Each stage reads everything the previous one writes (except the report's .md copy, which is for people).
    ingest_outputs = {out for out in outputs_of(stages["ingest"]) if not out.endswith(".md")}
    assert ingest_outputs <= set(paths_of(stages["preprocess"], "deps"))
    assert outputs_of(stages["preprocess"]) <= set(paths_of(stages["train"], "deps"))


def test_source_dependencies_exist(stages):
    for name in STAGES:
        for dep in paths_of(stages[name], "deps"):
            if not dep.startswith(("data/", "artifacts/")):
                assert (PROJECT_ROOT / dep).exists(), f"{name}: dependency {dep} does not exist"


@pytest.mark.parametrize("name", list(STAGES))
def test_imported_project_code_is_a_dependency(stages, name):
    """Every mlops_core module the stage loads is covered by a listed file or folder."""
    _, module = STAGES[name]
    code = (
        f"import importlib, json, sys; importlib.import_module({module!r}); "
        "print(json.dumps([m.__file__ for n, m in list(sys.modules.items()) "
        "if n.split('.')[0] == 'mlops_core' and getattr(m, '__file__', None)]))"
    )
    loaded = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    deps = paths_of(stages[name], "deps")

    def covered(source: str) -> bool:
        return any(source == dep or source.startswith(dep.rstrip("/") + "/") for dep in deps)

    missing = [
        source
        for source in sorted(display_path(Path(file)) for file in loaded)
        if not covered(source) and not source.startswith(NOT_DEPENDENCIES)
    ]
    assert not missing, f"{name} imports {missing}; add them to its deps in dvc.yaml"


def test_tracked_parameters_exist(stages, raw_params):
    for name in STAGES:
        for key in tracked_keys(stages[name]):
            value = raw_params
            for part in key.split("."):
                assert isinstance(value, dict) and part in value, f"{name}: {key} is not in {PARAMS_FILE}"
                value = value[part]


def test_tracked_sections_set_every_value_explicitly(raw_params):
    """A setting left to its default in config.py would change results without DVC noticing."""
    for section, model in (("data", DataConfig), ("preprocessing", PreprocessingConfig), ("training", TrainingConfig)):
        assert set(model.model_fields) <= set(raw_params[section]), f"set every {section} value in {PARAMS_FILE}"


def test_stages_track_the_settings_they_use(stages):
    assert "data" in tracked_keys(stages["ingest"])
    assert {"data.target_column", "preprocessing"} <= set(tracked_keys(stages["preprocess"]))
    assert "training" in tracked_keys(stages["train"])


def test_bytecode_is_not_a_dependency():
    ignored = (PROJECT_ROOT / ".dvcignore").read_text(encoding="utf-8").splitlines()
    assert "__pycache__/" in ignored and "*.pyc" in ignored


def _dvc_config(name: str) -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(PROJECT_ROOT / ".dvc" / name, encoding="utf-8")
    return config


def test_the_tracked_dvc_config_holds_no_machine_specific_settings():
    """The remote's folder is a local path (it contains the user name): it belongs in config.local."""
    config = _dvc_config("config")
    remotes = [section for section in config.sections() if section.startswith("'remote")]
    assert remotes == [], "move the remote to .dvc/config.local: dvc remote add --local --default ..."
    assert not config.has_option("core", "remote")
    assert config.get("core", "analytics", fallback=None) == "false"


def test_local_dvc_settings_stay_out_of_git():
    ignored = (PROJECT_ROOT / ".dvc" / ".gitignore").read_text(encoding="utf-8").split()
    assert {"/config.local", "/tmp", "/cache"} <= set(ignored)


@pytest.mark.skipif(not (PROJECT_ROOT / ".dvc" / "config.local").exists(), reason="no local DVC remote on this machine (e.g. CI)")
def test_a_default_remote_is_configured_locally():
    config = _dvc_config("config.local")
    default = config.get("core", "remote", fallback=None)
    assert default, "no default DVC remote (dvc remote add --local --default ...)"
    assert config.has_option(f"'remote \"{default}\"'", "url")
