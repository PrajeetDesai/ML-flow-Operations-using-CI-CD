"""The versioned release ZIP (scripts/build_release.py) and the CI steps that build, check and report it.

The workflow's own PowerShell steps are run here with simulated GitHub Actions variables, so their
logic is exercised before they ever run on GitHub.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from mlops_core import __version__
from mlops_core.config import PROJECT_ROOT

POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
needs_powershell = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")


@pytest.fixture(scope="module")
def release() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_release", PROJECT_ROOT / "scripts" / "build_release.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def built(release: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return release.build(tmp_path_factory.mktemp("dist"), "ci.7.abc1234")


def entries(archive: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(archive) as zf:
        return {info.filename: zf.read(info) for info in zf.infolist()}


def test_the_release_is_named_after_the_project_version_and_build(built: Path):
    assert built.name == f"end-to-end-mlops-{__version__}+ci.7.abc1234.zip"
    names = list(entries(built))
    assert all(name.startswith(f"end-to-end-mlops-{__version__}+ci.7.abc1234/") for name in names)


def test_the_release_holds_the_version_controlled_files_and_a_manifest(release: ModuleType, built: Path):
    files = entries(built)
    prefix = built.stem + "/"
    manifest = json.loads(files.pop(prefix + "RELEASE.json"))
    packed = {name.removeprefix(prefix): data for name, data in files.items()}

    assert sorted(packed) == release.release_files()
    for required in ("README.md", "dvc.yaml", "dvc.lock", "requirements.txt", "constraints.txt", ".env.example",
                     "scripts/start_mlops.ps1", "scripts/stop_mlops.ps1", "api/main.py", "configs/config.yaml"):
        assert required in packed, required
    assert (manifest["name"], manifest["version"], manifest["build"]) == ("end-to-end-mlops", __version__, "ci.7.abc1234")
    assert manifest["files"] == {path: hashlib.sha256(data).hexdigest() for path, data in packed.items()}


def test_secrets_data_and_machine_files_are_never_packed(built: Path):
    names = [name.split("/", 1)[1] for name in entries(built)]
    for name in names:
        assert name not in (".env", ".dvc/config.local"), name
        assert not name.startswith(("data/", "artifacts/", "mlartifacts/", "logs/", ".venv/", ".run/", "dist/")), name
        assert "__pycache__" not in name and not name.endswith((".pyc", ".log")), name


def test_the_build_is_reproducible(release: ModuleType, built: Path, tmp_path: Path):
    again = release.build(tmp_path, "ci.7.abc1234")
    assert again.read_bytes() == built.read_bytes()


def test_the_checksum_file_matches(built: Path):
    digest, name = (built.parent / f"{built.name}.sha256").read_text(encoding="utf-8").split()
    assert name == built.name
    assert digest == hashlib.sha256(built.read_bytes()).hexdigest()


def test_a_secret_file_stops_the_build(release: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(release, "release_files", lambda: ["README.md", ".env", "keys/server.pem"])
    with pytest.raises(PermissionError, match=r"\.env, keys/server\.pem"):
        release.build(tmp_path, "local")
    assert list(tmp_path.iterdir()) == []  # nothing written


@pytest.mark.parametrize("path", [".env", "sub/.env", ".env.production", ".dvc/config.local", "id_rsa", "a/b.key"])
def test_forbidden_patterns(release: ModuleType, path: str):
    assert release.forbidden([path]) == [path]


def test_the_env_example_is_allowed(release: ModuleType):
    assert release.forbidden([".env.example", "README.md"]) == []


def test_the_command_line_rejects_an_unsafe_build_name(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "scripts/build_release.py", "--output", str(tmp_path), "--build", "../evil"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 2
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- the workflow's release steps, run locally


def workflow_step(job: str, name: str) -> str:
    workflow = yaml.safe_load((PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    return next(step["run"] for step in workflow["jobs"][job]["steps"] if step["name"] == name)


def run_step(script: str, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run a workflow step the way GitHub's pwsh shell does (stop on errors, exit with the last exit code)."""
    assert POWERSHELL is not None
    wrapped = (
        "$ErrorActionPreference = 'stop'\n" + script
        + "\nif ((Test-Path -LiteralPath variable:\\LASTEXITCODE)) { exit $LASTEXITCODE }\n"
    )
    path = cwd / "step.ps1"
    path.write_text(wrapped, encoding="utf-8-sig")  # BOM: Windows PowerShell 5.1 then reads it as UTF-8
    full_env = {**os.environ, **env, "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])}
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(path)],
        cwd=cwd, capture_output=True, text=True, timeout=300, env=full_env,
    )


@needs_powershell
def test_the_release_steps_build_check_and_name_the_artifact(tmp_path: Path):
    output, summary = tmp_path / "github_output", tmp_path / "summary.md"
    output.touch()
    env = {
        "GITHUB_RUN_NUMBER": "42", "GITHUB_SHA": "1a2b3c4d5e6f7a8b9c0d", "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    work = tmp_path / "work"
    work.mkdir()
    # The step runs build_release.py from the project root; here the project root is copied by path
    build = workflow_step("release", "Build the release ZIP (version from src/mlops_core/__init__.py)")
    build = build.replace("python scripts/build_release.py", f'python "{PROJECT_ROOT / "scripts" / "build_release.py"}"')

    built = run_step(build, work, env)
    assert built.returncode == 0, built.stdout + built.stderr
    name = f"end-to-end-mlops-{__version__}+ci.42.1a2b3c4"
    assert re.search(rf"^name={re.escape(name)}$", output.read_text(encoding="utf-8-sig"), re.M)
    assert (work / "dist" / f"{name}.zip").is_file() and (work / "dist" / f"{name}.zip.sha256").is_file()

    checked = run_step(workflow_step("release", "Check the release ZIP (checksum and manifest)"), work, env)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "### Release package" in summary.read_text(encoding="utf-8-sig")

    zip_path = work / "dist" / f"{name}.zip"
    zip_path.write_bytes(zip_path.read_bytes() + b"tampered")
    tampered = run_step(workflow_step("release", "Check the release ZIP (checksum and manifest)"), work, env)
    assert tampered.returncode != 0
    assert "SHA-256 mismatch" in tampered.stdout + tampered.stderr


@needs_powershell
@pytest.mark.parametrize("results, code", [({"verify": "success", "release": "success"}, 0),
                                           ({"verify": "failure", "release": "skipped"}, 1)])
def test_the_ci_result_step_fails_unless_every_job_succeeded(tmp_path: Path, results: dict[str, str], code: int):
    summary = tmp_path / "summary.md"
    needs = json.dumps({job: {"result": result, "outputs": {}} for job, result in results.items()})
    step = workflow_step("ci-result", "Report the result of every job")

    result = run_step(step, tmp_path, {"NEEDS": needs, "GITHUB_STEP_SUMMARY": str(summary)})

    assert result.returncode == code, result.stdout + result.stderr
    text = summary.read_text(encoding="utf-8-sig")
    assert all(f"| {job} | {status} |" in text for job, status in results.items())
    if code:
        assert "::error title=CI failed::These jobs did not succeed: verify, release" in result.stdout
