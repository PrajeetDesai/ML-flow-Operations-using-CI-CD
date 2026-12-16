"""CI workflow (.github/workflows/ci.yml) and its helper scripts.

GitHub Actions cannot run locally, so these checks catch what would otherwise only fail after a
push: triggers, permissions, Docker creeping back in, steps that skip part of the verification, paths
and versions that drifted from the project, unknown expression contexts, PowerShell syntax errors,
and the behaviour of the helper scripts (JUnit summary, quality gate, DVC data check).
"""

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from mlops_core.config import PROJECT_ROOT
from mlops_core.pipelines.monitoring import monitoring_dir
from mlops_core.pipelines.training import training_paths
from mlops_core.utils.paths import display_path

WORKFLOW_FILE = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
CI_SCRIPTS = PROJECT_ROOT / ".github" / "scripts"

# Only GitHub's own actions, at major versions known to exist (no third-party code runs in CI)
ACTIONS = {"actions/checkout": "v7", "actions/setup-python": "v7", "actions/upload-artifact": "v7"}  # Node.js 24
RUNNERS = {"ubuntu-24.04", "windows-2025"}
EXPRESSION = re.compile(r"\$\{\{(.*?)\}\}", re.S)
CONTEXTS = {"github", "env", "matrix", "runner", "needs", "steps", "job", "strategy", "inputs", "vars"}
FUNCTIONS = {"always", "failure", "success", "cancelled", "toJSON", "fromJSON", "hashFiles", "contains",
             "startsWith", "endsWith", "format", "join"}
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def jobs(workflow):
    return workflow["jobs"]


def triggers(workflow):
    return workflow.get("on", workflow.get(True))  # YAML 1.1 (PyYAML) reads the key `on` as True


def steps(jobs):
    for job_id, job in jobs.items():
        for step in job["steps"]:
            yield job_id, step


def run_scripts(jobs):
    return [(job_id, step["name"], step["run"]) for job_id, step in steps(jobs) if "run" in step]


def step_index(jobs, job_id, name):
    return next(i for i, step in enumerate(jobs[job_id]["steps"]) if step["name"] == name)


def commands(jobs, job_id):
    return [step["run"] for step in jobs[job_id]["steps"] if "run" in step]


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, CI_SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the file executes
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- events, permissions, jobs


def test_runs_on_pushes_and_pull_requests_to_main_and_on_demand(workflow):
    on = triggers(workflow)
    assert set(on) == {"push", "pull_request", "workflow_dispatch"}
    for event in ("push", "pull_request"):
        assert on[event] == {"branches": ["main"]}  # every change, documentation too: it is in the release
    assert "pull_request_target" not in on  # would run with write access on code from forks


def test_read_only_no_secrets_no_deployment_no_docker(workflow, jobs):
    assert workflow["permissions"] == {"contents": "read"}
    text = WORKFLOW_FILE.read_text(encoding="utf-8")
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#")).lower()
    for forbidden in ("secrets.", "environment:", "id-token", "deploy", "docker"):  # CI must not need Docker
        assert forbidden not in body, forbidden
    assert all("permissions" not in job for job in jobs.values())


def test_every_job_is_named_bounded_and_on_a_pinned_runner(jobs):
    for job_id, job in jobs.items():
        assert job.get("name"), job_id
        runner = job["runs-on"]
        if runner == "${{ matrix.os }}":
            assert set(job["strategy"]["matrix"]["os"]) == RUNNERS, job_id
            assert job["strategy"]["fail-fast"] is False, job_id
        else:
            assert runner in RUNNERS, job_id
        assert isinstance(job["timeout-minutes"], int) and 0 < job["timeout-minutes"] <= 60, job_id


def test_verification_and_pipeline_run_on_linux_and_windows(jobs):
    for job_id in ("verify", "pipeline"):
        assert jobs[job_id]["runs-on"] == "${{ matrix.os }}"
        assert set(jobs[job_id]["strategy"]["matrix"]["os"]) == RUNNERS


def test_every_step_is_named_and_does_one_thing(jobs):
    for job_id, step in steps(jobs):
        assert step.get("name"), f"{job_id}: unnamed step"
        assert ("uses" in step) != ("run" in step), f"{job_id}: {step['name']}"


def test_only_official_actions_at_known_major_versions(jobs):
    used = {step["uses"] for _, step in steps(jobs) if "uses" in step}
    assert used == {f"{action}@{version}" for action, version in ACTIONS.items()}


def test_ci_result_reports_every_job(jobs):
    result = jobs["ci-result"]
    assert result["if"] == "always()"  # also runs, and fails, when a job failed or was cancelled
    assert set(result["needs"]) == set(jobs) - {"ci-result"}
    for job_id, job in jobs.items():
        assert set(job.get("needs", [])) <= set(jobs), job_id


def test_python_version_matches_this_interpreter_and_the_legacy_images(workflow):
    version = workflow["env"]["PYTHON_VERSION"]
    assert f"{sys.version_info.major}.{sys.version_info.minor}" == version
    for dockerfile in ("docker/api/Dockerfile", "docker/mlflow/Dockerfile"):  # optional Docker setup
        text = (PROJECT_ROOT / dockerfile).read_text(encoding="utf-8")
        assert f"ARG PYTHON_VERSION={version}\n" in text, dockerfile


def test_powershell_is_the_default_shell(workflow, jobs):
    assert workflow["defaults"]["run"]["shell"] == "pwsh"
    for job_id, step in steps(jobs):
        assert "shell" not in step, f"{job_id}: {step['name']}"


# ---------------------------------------------------------------- verification job


def test_verification_runs_every_check_after_installing(jobs):
    verify = jobs["verify"]["steps"]
    order = {step["name"]: index for index, step in enumerate(verify)}
    run = {step["name"]: step.get("run", "") for step in verify}
    install = order["Install the project (verified package versions)"]
    expected = {
        "Verify the environment (every dependency imports)": "python scripts/verify_env.py",
        "Check the installed packages are compatible": "python -m pip check",
        "Compile every Python file (syntax check)": "python -m compileall -q",
        "Lint the Python code (Ruff)": "ruff check --output-format=github .",
        "Run the complete test suite": "python -m pytest",
    }
    for name, command in expected.items():
        assert order[name] > install, name
        assert run[name].startswith(command), name


def test_the_complete_test_suite_runs(jobs):
    """No test files, markers or keywords are selected: every test runs on both systems."""
    [command] = [s["run"] for s in jobs["verify"]["steps"] if s["name"] == "Run the complete test suite"]
    assert command.startswith("python -m pytest ")
    options = command.removeprefix("python -m pytest ").split()
    assert not any(option.startswith(("tests", "-k", "-m", "--deselect", "--ignore", "--lf")) for option in options)


def test_ruff_is_pinned_and_runs_the_configured_rules(jobs):
    dev = (PROJECT_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert re.search(r"^ruff==\d+\.\d+\.\d+$", dev, re.M)

    import tomllib

    ruff = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["ruff"]
    assert ruff["lint"]["select"] == ["E4", "E7", "E9", "F"]
    for path in ruff["lint"]["per-file-ignores"]:
        assert (PROJECT_ROOT / path).is_file(), path


def test_syntax_check_covers_every_python_folder(jobs):
    [command] = [s["run"] for _, s in steps(jobs) if "run" in s and "compileall" in s["run"]]
    folders = set(command.split()[command.split().index("-q") + 1:])
    not_code = {".venv", ".git", ".dvc", "data", "artifacts", "mlartifacts", "logs", "dist", ".run"}
    with_python = {
        folder.name for folder in PROJECT_ROOT.iterdir()
        if folder.is_dir() and folder.name not in not_code and any(folder.rglob("*.py"))
    }
    assert {folder.split("/")[0] for folder in folders} >= with_python
    assert all((PROJECT_ROOT / folder).is_dir() for folder in folders)


def test_installs_use_the_verified_versions(jobs):
    installs = [s["run"] for _, s in steps(jobs) if "run" in s and "pip install -r requirements.txt" in s["run"]]
    assert len(installs) == 2 and all("-c constraints.txt" in command for command in installs)


def pins(path):
    pinned = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pinned[re.sub(r"[-_.]+", "-", re.sub(r"\[.*\]", "", name)).lower()] = version.strip()
    return pinned


def test_constraints_agree_with_requirements():
    """requirements.txt changed without regenerating constraints.txt (see its header) fails here, not in CI."""
    required, constraints = pins(PROJECT_ROOT / "requirements.txt"), pins(PROJECT_ROOT / "constraints.txt")
    mismatched = {name: (version, constraints.get(name)) for name, version in required.items()
                  if constraints.get(name) != version}
    assert not mismatched, f"requirements.txt vs constraints.txt: {mismatched}"


def test_failures_are_reported_even_when_the_tests_fail(jobs):
    verify = jobs["verify"]["steps"]
    run = step_index(jobs, "verify", "Run the complete test suite")
    for name in ("Summarize the test results", "Upload the test report"):
        index = step_index(jobs, "verify", name)
        assert index > run and verify[index]["if"] == "always()", name
    assert "-o junit_family=xunit1" in verify[run]["run"]  # the summary needs file and line


# ---------------------------------------------------------------- pipeline job


def test_pipeline_job_runs_the_stages_in_order_on_the_real_outputs(jobs, project_config):
    run = commands(jobs, "pipeline")
    order = [next(i for i, c in enumerate(run) if script in c) for script in (
        "run_ingestion.py", "run_preprocessing.py", "check_dvc_data.py", "run_training.py", "quality_gate.py",
        "run_monitoring.py",
    )]
    assert order == sorted(order)
    text = "\n".join(run)
    assert f"--current {display_path(project_config.raw_data_path)}" in text
    assert f"--scores {display_path(training_paths(project_config).scores)}" in text
    assert display_path(training_paths(project_config).report) in text
    assert f"{display_path(monitoring_dir(project_config))}/*/summary.md" in text
    assert 0 < float(jobs["pipeline"]["env"]["MIN_TEST_F1"]) < 1


def test_the_dvc_check_covers_the_tracked_datasets(project_config):
    check = load_script("check_dvc_data")
    lock = yaml.safe_load((PROJECT_ROOT / "dvc.lock").read_text(encoding="utf-8"))
    outs = {out["path"] for stage in ("ingest", "preprocess") for out in lock["stages"][stage]["outs"]}
    assert set(check.DATASETS) == {path for path in outs if path.endswith(".csv")}
    assert display_path(project_config.raw_data_path) in check.DATASETS


def test_referenced_scripts_exist(jobs):
    for job_id, name, script in run_scripts(jobs):
        for path in re.findall(r"((?:\.github/)?scripts/[\w./-]+\.py)", script):
            assert (PROJECT_ROOT / path).is_file(), f"{job_id} / {name}: {path}"


# ---------------------------------------------------------------- release job


def test_the_release_is_built_only_after_verification_and_pipeline(jobs):
    release = jobs["release"]
    assert set(release["needs"]) == {"verify", "pipeline"}
    assert "if" not in release  # runs only when both succeeded
    build = release["steps"][step_index(jobs, "release", "Build the release ZIP (version from src/mlops_core/__init__.py)")]
    assert build["id"] == "build"
    assert "python scripts/build_release.py --output dist --build $build" in build["run"]
    assert "GITHUB_RUN_NUMBER" in build["run"] and "GITHUB_SHA" in build["run"]
    assert "GITHUB_OUTPUT" in build["run"]


def test_the_release_is_checked_and_uploaded_as_an_artifact(jobs):
    release = jobs["release"]["steps"]
    check = release[step_index(jobs, "release", "Check the release ZIP (checksum and manifest)")]["run"]
    assert "Get-FileHash" in check and "RELEASE.json" in check
    upload = release[-1]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["name"] == "${{ steps.build.outputs.name }}"
    assert upload["with"]["path"].split() == ["dist/*.zip", "dist/*.zip.sha256"]
    assert upload["with"]["if-no-files-found"] == "error"


# ---------------------------------------------------------------- expressions and PowerShell syntax


def strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def matrix_keys(job):
    matrix = job.get("strategy", {}).get("matrix", {})
    keys = {key for key in matrix if key not in ("include", "exclude")}
    return keys | {key for entry in matrix.get("include", []) for key in entry}


def test_expressions_use_known_contexts(workflow, jobs):
    for text in strings({key: value for key, value in workflow.items() if key != "jobs"}):
        for expression in EXPRESSION.findall(text):
            assert re.match(r"\s*(github|env)\.", expression), expression
    for job_id, job in jobs.items():
        env_names = set(workflow.get("env", {})) | set(job.get("env", {}))
        step_ids = {step["id"] for step in job["steps"] if "id" in step}
        for expression in (e for text in strings(job) for e in EXPRESSION.findall(text)):
            for root, attribute in re.findall(r"(?<![\w.'\"])([A-Za-z_]\w*)(?:\.([\w-]+))?", expression):
                if root in ("true", "false", "null") or (root in FUNCTIONS and f"{root}(" in expression):
                    continue
                assert root in CONTEXTS, f"{job_id}: unknown context {root!r} in ${{{{{expression}}}}}"
                if root == "matrix":
                    assert attribute in matrix_keys(job), f"{job_id}: matrix.{attribute}"
                if root == "needs" and attribute:
                    assert attribute in job.get("needs", []), f"{job_id}: needs.{attribute}"
                if root == "steps":
                    assert attribute in step_ids, f"{job_id}: steps.{attribute}"
                if root == "env" and attribute:
                    step_env = {k for step in job["steps"] for k in step.get("env", {})}
                    assert attribute in env_names | step_env, f"{job_id}: env.{attribute}"
        # runner and steps are not available in job-level env
        for value in job.get("env", {}).values():
            assert not re.search(r"\$\{\{[^}]*\b(runner|steps)\.", str(value)), f"{job_id}: job env uses {value}"


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")
def test_run_scripts_are_valid_powershell(jobs, tmp_path):
    scripts = {}
    for index, (job_id, name, script) in enumerate(run_scripts(jobs)):
        path = tmp_path / f"step{index}.ps1"
        path.write_text(EXPRESSION.sub("PLACEHOLDER", script), encoding="utf-8")
        scripts[str(path)] = f"{job_id} / {name}"
    listing = ", ".join(f"'{path}'" for path in scripts)
    command = (
        f"foreach ($f in @({listing})) {{ $errors = $null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$null, [ref]$errors); "
        "foreach ($e in $errors) { Write-Output \"${f}: $($e.Message)\" } }"
    )
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=120)
    problems = [line for line in result.stdout.splitlines() if line.strip()]
    for path, label in scripts.items():
        problems = [line.replace(path, label) for line in problems]
    assert result.returncode == 0 and not problems, problems or result.stderr


def test_workflow_file_is_plain_lf_yaml():
    raw = WORKFLOW_FILE.read_bytes()
    assert b"\r" not in raw and b"\t" not in raw
    # no YAML anchors or aliases: GitHub accepts them only recently, and older tools reject them
    events = list(yaml.parse(raw.decode("utf-8")))
    assert not any(getattr(event, "anchor", None) for event in events)
    assert not any(isinstance(event, yaml.AliasEvent) for event in events)


# ---------------------------------------------------------------- quality gate and DVC data check


@pytest.fixture
def scores_file(tmp_path):
    def write(f1: float) -> Path:
        path = tmp_path / "scores.json"
        path.write_text(json.dumps({"selected_model": "logistic_regression", "test": {"f1": f1}}), encoding="utf-8")
        return path

    return write


def test_quality_gate_passes_and_fails_on_the_threshold(scores_file, tmp_path, monkeypatch, capsys):
    gate = load_script("quality_gate")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    assert gate.main(["--scores", str(scores_file(0.95)), "--min-f1", "0.90"]) == 0
    assert "::notice title=Model quality gate::passed: Selected model: logistic_regression" in capsys.readouterr().out
    assert gate.main(["--scores", str(scores_file(0.90)), "--min-f1", "0.90"]) == 0  # the minimum itself passes
    assert gate.main(["--scores", str(scores_file(0.85)), "--min-f1", "0.90"]) == 1
    assert "::error title=Model quality gate::logistic_regression has test F1 0.850000" in capsys.readouterr().out
    assert gate.main(["--scores", str(tmp_path / "missing.json"), "--min-f1", "0.90"]) == 2
    assert summary.read_text(encoding="utf-8").count("Model quality gate: passed") == 2


def make_lock(root: Path, files: dict[str, bytes], recorded: dict[str, bytes] | None = None) -> None:
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    recorded = recorded or files
    outs = [{"path": path, "md5": hashlib.md5(data).hexdigest()} for path, data in recorded.items()]
    (root / "dvc.lock").write_text(yaml.safe_dump({"schema": "2.0", "stages": {"s": {"outs": outs}}}), encoding="utf-8")


DATA = {
    "data/raw/wine.csv": b"alcohol,target\n14.23,0\n",
    "data/processed/train.csv": b"alcohol,target\n0.5,0\n",
    "data/processed/test.csv": b"alcohol,target\n-0.5,1\n",
}


def test_dvc_data_check_accepts_identical_data(tmp_path, capsys):
    make_lock(tmp_path, DATA)
    assert load_script("check_dvc_data").main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count(": identical") == 3
    assert "::notice title=DVC data check::All 3 datasets are byte-identical to dvc.lock" in out


def test_dvc_data_check_reports_different_bytes(tmp_path, capsys):
    crlf = {**DATA, "data/processed/train.csv": DATA["data/processed/train.csv"].replace(b"\n", b"\r\n")}
    make_lock(tmp_path, crlf, recorded=DATA)  # e.g. Windows line endings: DVC would see changed data
    assert load_script("check_dvc_data").main([str(tmp_path)]) == 1
    assert "::error title=DVC data check::data/processed/train.csv differs" in capsys.readouterr().out


def test_dvc_data_check_reports_missing_files(tmp_path):
    make_lock(tmp_path, DATA)
    (tmp_path / "data/processed/test.csv").unlink()
    assert load_script("check_dvc_data").main([str(tmp_path)]) == 2


def test_the_real_data_matches_dvc_lock():
    """The datasets in this workspace are the versions dvc.lock records (when they are present)."""
    if not all((PROJECT_ROOT / path).is_file() for path in DATA):
        pytest.skip("datasets not generated in this checkout (dvc pull or dvc repro)")
    assert load_script("check_dvc_data").main([]) == 0


# ---------------------------------------------------------------- JUnit summary script


@pytest.fixture(scope="module")
def junit_summary():
    module = load_script("junit_summary")
    yield module
    sys.modules.pop("junit_summary", None)


SAMPLE_TESTS = '''
import pytest

def helper(value):
    assert value == 2, "value: should be 2, 100%"

def test_passes():
    assert True

def test_fails_in_helper():
    helper(3)

@pytest.fixture
def broken():
    raise RuntimeError("fixture <exploded>")

def test_errors(broken):
    pass

@pytest.mark.skip(reason="not today")
def test_skipped():
    pass
'''


@pytest.fixture(scope="module")
def sample_report(tmp_path_factory):
    """A real pytest JUnit report (xunit1) with one pass, failure, error and skip."""
    root = tmp_path_factory.mktemp("junit")
    (root / "tests").mkdir()
    (root / "tests" / "test_sample.py").write_text(textwrap.dedent(SAMPLE_TESTS), encoding="utf-8")
    report = root / "report.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_sample.py", "-q", "-p", "no:cacheprovider",
         "-o", "junit_family=xunit1", f"--junitxml={report}"],
        cwd=root, capture_output=True, text=True,
    )
    return report


def test_summary_counts_and_lists_the_failures(junit_summary, sample_report, tmp_path, monkeypatch, capsys):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    assert junit_summary.main(["--title", "Tests (demo)", str(sample_report)]) == 0

    summary = summary_file.read_text(encoding="utf-8")
    assert "### Tests (demo): FAILED: 2 of 4 tests" in summary
    assert "| 1 | 1 | 1 | 1 |" in summary
    assert "<code>tests/test_sample.py::test_fails_in_helper</code> (tests/test_sample.py:5)" in summary
    assert "fixture &lt;exploded&gt;" in summary  # HTML in messages is escaped
    lines = capsys.readouterr().out.splitlines()
    annotations = [line for line in lines if line.startswith("::error")]
    assert len(annotations) == 2
    assert lines[-1] == "::notice title=Tests (demo)::4 tests: 1 passed, 1 failed, 1 errored, 1 skipped"
    assert annotations[0].startswith("::error file=tests/test_sample.py,line=5,title=Tests (demo)%3A tests/test_sample.py%3A%3A")
    assert "value: should be 2, 100%25" in annotations[0]  # % escaped in the message
    assert "%0A" in annotations[0] and "\n" not in annotations[0]


def test_summary_when_the_tests_did_not_run(junit_summary, tmp_path, monkeypatch, capsys):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    assert junit_summary.main(["--title", "Tests (api)", str(tmp_path / "missing.xml")]) == 0

    assert "NO RESULTS: the tests did not run" in summary_file.read_text(encoding="utf-8")
    assert "not found" in summary_file.read_text(encoding="utf-8")
    assert capsys.readouterr().out.startswith("::warning title=Tests (api)::No test results")


def test_summary_of_a_passing_run(junit_summary, tmp_path, monkeypatch, capsys):
    report = tmp_path / "ok.xml"
    report.write_text(
        '<testsuites><testsuite name="pytest" time="1.5"><testcase classname="tests.test_a" name="test_x" '
        'file="tests/test_a.py" line="3" time="0.1"/></testsuite></testsuites>',
        encoding="utf-8",
    )
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert junit_summary.main([str(report)]) == 0

    out = capsys.readouterr().out
    assert "### Tests: passed: all 1 tests" in out and "::error" not in out
    assert "::notice title=Tests::1 tests: 1 passed, 0 failed, 0 errored, 0 skipped" in out
