"""What may be published: no secrets, personal paths or machine settings in the files Git would commit,
and an .env.example that documents the native settings without holding any real value.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from mlops_core.config import ENV_OVERRIDES, PROJECT_ROOT

GIT = shutil.which("git")
needs_git = pytest.mark.skipif(
    GIT is None or not (PROJECT_ROOT / ".git").exists(), reason="not a Git checkout"
)

# Read by the native scripts and the Python code; .env.example must document each of them.
NATIVE_SETTINGS = {
    "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "POSTGRES_HOST", "POSTGRES_PORT",
    "MLFLOW_PORT", "MLFLOW_WORKERS", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME",
    "MLFLOW_DISABLE_TELEMETRY", "MLFLOW_DISABLE_AGENT_HINT", "API_HOST", "API_PORT", "LOG_LEVEL",
}
DOCKER_ONLY = {"API_WORKERS", "DOCKER_PUBLISH_ADDRESS"}  # read only by the optional docker-compose.yml

SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Windows profile path": re.compile(r"\b[A-Za-z]:[\\/]+Users[\\/]+(?![%<{$]|Public\b|Default\b)[\w.-]+", re.I),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.(?:com|org)\b)[A-Za-z0-9-]+\.[A-Za-z]{2,}\b"),
}
ALLOWED_EMAILS = ("noreply@anthropic.com", "@users.noreply.github.com")


def env_example() -> tuple[dict[str, str], set[str]]:
    """(active KEY -> value, commented-out keys) of .env.example."""
    active, commented = {}, set()
    for line in (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if match := re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line):
            active[match.group(1)] = match.group(2)
        elif match := re.match(r"^#\s*([A-Z][A-Z0-9_]*)=", line):
            commented.add(match.group(1))
    return active, commented


def committable_files() -> list[str]:
    output = subprocess.run(
        [GIT or "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, encoding="utf-8",
    ).stdout
    return sorted(path for path in output.split("\0") if path and (PROJECT_ROOT / path).is_file())


# ---------------------------------------------------------------- .env.example


def test_env_example_documents_every_native_setting():
    active, _ = env_example()
    assert NATIVE_SETTINGS <= set(active), NATIVE_SETTINGS - set(active)
    assert set(ENV_OVERRIDES) <= set(active)


def test_docker_settings_are_optional_and_commented_out():
    active, commented = env_example()
    assert DOCKER_ONLY <= commented
    assert not DOCKER_ONLY & set(active)


def test_env_example_holds_no_real_secret():
    active, _ = env_example()
    assert active["POSTGRES_PASSWORD"] == "change-me"  # a placeholder the scripts refuse to use
    for key, value in active.items():
        if re.search(r"PASSWORD|SECRET|TOKEN|KEY", key) and key != "POSTGRES_PASSWORD":
            assert value in ("", "change-me"), key


# ---------------------------------------------------------------- what Git may commit


@needs_git
@pytest.mark.parametrize(
    "path",
    [".env", ".dvc/config.local", ".venv/pyvenv.cfg", ".dvc/cache/files/md5/00/x", ".dvc/tmp/lock",
     ".run/api.json", "logs/services/api.err.log", "artifacts/model_cache/x", "mlartifacts/1/x",
     "data/raw/wine.csv", "data/monitoring/predictions/2026-01-01.jsonl", "dist/release.zip"],
)
def test_private_and_generated_files_are_ignored(path: str):
    result = subprocess.run([GIT or "git", "check-ignore", "-q", path], cwd=PROJECT_ROOT)
    assert result.returncode == 0, f"{path} is not ignored by Git"


@needs_git
def test_committable_files_hold_no_secrets_personal_paths_or_emails():
    problems = []
    for path in committable_files():
        try:
            text = (PROJECT_ROOT / path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary file
        for line_number, line in enumerate(text.splitlines(), 1):
            for kind, pattern in SECRET_PATTERNS.items():
                for match in pattern.finditer(line):
                    if kind == "email address" and match.group(0).endswith(ALLOWED_EMAILS):
                        continue
                    problems.append(f"{path}:{line_number}: {kind}")
    assert not problems, "\n".join(problems)


@needs_git
def test_tracked_dvc_config_names_no_machine_path():
    config = (PROJECT_ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    assert "url" not in config and "remote" not in config  # the remote lives in .dvc/config.local
