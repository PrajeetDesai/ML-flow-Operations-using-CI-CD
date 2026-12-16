"""The native (Docker-free) service scripts: scripts/start_mlops.ps1, stop_mlops.ps1 and service_settings.py.

The PowerShell tests run the real scripts from a copy of the scripts folder in a temporary project, so
they never touch the real services. They need Windows (process ids, taskkill, Get-NetTCPConnection);
the settings helper is tested everywhere.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from mlops_core.config import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"
PS_SCRIPTS = ("start_mlops.ps1", "stop_mlops.ps1", "mlops_services.ps1")
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")
windows_only = pytest.mark.skipif(
    sys.platform != "win32" or POWERSHELL is None, reason="the service scripts manage Windows processes"
)


def run_settings(**env: str) -> subprocess.CompletedProcess[str]:
    """scripts/service_settings.py with the given variables (real variables win over .env)."""
    return subprocess.run(
        [sys.executable, "scripts/service_settings.py"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "POSTGRES_PASSWORD": "a-test-password", **env},
    )


# ---------------------------------------------------------------- settings helper (all platforms)


def test_settings_helper_reports_what_the_scripts_need_without_secrets():
    result = run_settings(MLFLOW_WORKERS="2", MLFLOW_PORT="5000", MLFLOW_TRACKING_URI="http://127.0.0.1:5000")

    assert result.returncode == 0, result.stderr
    settings = json.loads(result.stdout)
    assert settings["mlflow_local"] is True and settings["mlflow_workers"] == 2
    assert settings["mlflow_health_url"] == "http://127.0.0.1:5000/health"
    assert settings["api_url"].startswith("http://")
    assert "a-test-password" not in result.stdout + result.stderr
    assert not any("password" in key for key in settings)


@pytest.mark.parametrize(
    "env, message",
    [
        ({"POSTGRES_PASSWORD": "change-me"}, "POSTGRES_PASSWORD is not set"),
        ({"MLFLOW_PORT": "fifty"}, "MLFLOW_PORT must be a port number"),
        ({"MLFLOW_WORKERS": "0"}, "MLFLOW_WORKERS must be a whole number"),
        ({"MLFLOW_PORT": "5001", "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000"}, "uses port 5000"),
    ],
    ids=["placeholder-password", "bad-port", "bad-workers", "port-mismatch"],
)
def test_settings_helper_rejects_invalid_configuration(env: dict[str, str], message: str):
    result = run_settings(**env)
    assert result.returncode == 2
    assert message in result.stderr


def test_an_all_interfaces_api_host_is_probed_on_localhost():
    settings = json.loads(run_settings(API_HOST="0.0.0.0", API_PORT="8085").stdout)
    assert settings["api_url"] == "http://127.0.0.1:8085"


# ---------------------------------------------------------------- the PowerShell scripts


def test_scripts_are_ascii_and_never_run_docker():
    """Windows PowerShell 5.1 reads a script without a byte-order mark as ANSI, so they stay ASCII."""
    docker_command = re.compile(r"\bdocker(?:-compose)?(?:\.exe)?\s+(?:compose|run|start|exec|up|ps|pull)\b", re.I)
    for name in (*PS_SCRIPTS, "service_settings.py"):
        text = (SCRIPTS / name).read_bytes()
        assert text.isascii(), name
        assert not docker_command.search(text.decode()), name


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")
def test_powershell_scripts_parse():
    paths = ", ".join(f"'{SCRIPTS / name}'" for name in (*PS_SCRIPTS, "local_postgres.ps1"))
    command = (
        f"$failed = 0; foreach ($f in @({paths})) {{ $errors = $null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$null, [ref]$errors); "
        "foreach ($e in $errors) { Write-Output \"${f}:$($e.Extent.StartLineNumber): $($e.Message)\"; $failed = 1 } }; "
        "exit $failed"
    )
    result = subprocess.run(
        [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A temporary project with a copy of the service scripts (no .venv, no .env, no services)."""
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    for name in PS_SCRIPTS:
        shutil.copy(SCRIPTS / name, root / "scripts" / name)
    (root / ".run").mkdir()
    return root


def run_script(project: Path, name: str, *args: str) -> subprocess.CompletedProcess[str]:
    assert POWERSHELL is not None
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(project / "scripts" / name), *args],
        capture_output=True, text=True, timeout=120,
    )


def process_start_time(pid: int) -> str:
    """The start time PowerShell reports for ``pid`` (what start_mlops.ps1 records)."""
    assert POWERSHELL is not None
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
         f"(Get-Process -Id {pid}).StartTime.ToUniversalTime().ToString('o')"],
        capture_output=True, text=True, timeout=60, check=True,
    )
    return result.stdout.strip()


def write_record(project: Path, name: str, pid: int, start_time: str) -> Path:
    path = project / ".run" / f"{name}.json"
    record = {"name": name, "pid": pid, "start_time": start_time, "port": 0, "descendants": []}
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


@pytest.fixture
def dummy_service() -> Iterator[subprocess.Popen[bytes]]:
    """A process standing in for a service started by start_mlops.ps1."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        yield process
    finally:
        if process.poll() is None:
            process.kill()


@windows_only
def test_stop_stops_a_recorded_service_and_removes_its_record(project: Path, dummy_service: subprocess.Popen[bytes]):
    record = write_record(project, "api", dummy_service.pid, process_start_time(dummy_service.pid))

    result = run_script(project, "stop_mlops.ps1", "-KeepPostgres")

    assert result.returncode == 0, result.stdout + result.stderr
    deadline = time.monotonic() + 10
    while dummy_service.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    assert dummy_service.poll() is not None, "the recorded process is still running"
    assert not record.exists()
    assert "api stopped" in result.stdout


@windows_only
def test_stop_never_touches_a_process_that_reused_a_recorded_id(project: Path, dummy_service: subprocess.Popen[bytes]):
    """Same process id, different start time: another program now has that id, so it is left alone."""
    record = write_record(project, "mlflow", dummy_service.pid, "2020-01-01T00:00:00.0000000Z")

    result = run_script(project, "stop_mlops.ps1", "-KeepPostgres")

    assert result.returncode == 0, result.stdout + result.stderr
    assert dummy_service.poll() is None, "a process that was not started by the scripts was stopped"
    assert not record.exists()
    assert "not running (removing its stale record)" in result.stdout


@windows_only
def test_stop_carries_on_when_taskkill_reports_a_process_that_already_exited(
    project: Path, dummy_service: subprocess.Popen[bytes]
):
    """The venv launcher exits by itself once taskkill has killed its child, and taskkill then reports
    on stderr that it could not terminate it. Windows PowerShell 5.1 used to turn that line into a
    terminating error under "Stop", which aborted stop_mlops.ps1 before it removed the record and before
    it stopped the next service. A stand-in taskkill.exe function writes that line, then runs the real one."""
    assert POWERSHELL is not None
    record = write_record(project, "api", dummy_service.pid, process_start_time(dummy_service.pid))
    command = (
        "function taskkill.exe { "
        "& cmd.exe /d /c '(echo ERROR: The process with PID 1 could not be terminated.)1>&2'; "
        "& \"$env:SystemRoot\\System32\\taskkill.exe\" @args }; "
        f"& '{project / 'scripts' / 'stop_mlops.ps1'}' -KeepPostgres; exit $LASTEXITCODE"
    )

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "api stopped" in result.stdout and "PostgreSQL" in result.stdout
    deadline = time.monotonic() + 10
    while dummy_service.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    assert dummy_service.poll() is not None, "the recorded process is still running"
    assert not record.exists()


@windows_only
def test_native_programs_report_their_exit_code_and_whole_stderr_under_stop():
    """Invoke-NativeCommand is how the scripts run native programs: stderr must not abort them."""
    assert POWERSHELL is not None
    command = (
        f"$ErrorActionPreference = 'Stop'; . '{SCRIPTS / 'mlops_services.ps1'}'; "
        "Invoke-NativeCommand 'cmd.exe' @('/d', '/c', "
        "'(echo out-1)& (echo err-1)1>&2 & (echo err-2)1>&2 & exit /b 3') | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"ExitCode": 3, "Output": ["out-1"], "Error": "err-1\nerr-2"}


def test_native_stderr_is_redirected_only_inside_invoke_native_command():
    """Anywhere else, "2>" under $ErrorActionPreference = "Stop" makes the first stderr line fatal.
    Text inside strings (such as the command line given to cmd.exe) is not a PowerShell redirection."""
    strings = re.compile(r'"(?:[^"`]|`.)*"|\'(?:[^\']|\'\')*\'')
    for name in PS_SCRIPTS:
        for number, line in enumerate((SCRIPTS / name).read_text(encoding="ascii").splitlines(), 1):
            code = strings.sub('""', line).split("#", 1)[0]
            if re.search(r"(?<![*\w])2>", code):
                assert name == "mlops_services.ps1" and "& $FilePath @ArgumentList 2>&1" in code, f"{name}:{number}"


def run_captured(command: str, limit: float = 15.0) -> tuple[int, str | None]:
    """PowerShell with its output read through a pipe, as Python, a CI system or another program reads
    start_mlops.ps1's output. Returns the exit code and the output, or None for the output if the pipe was
    still open ``limit`` seconds after PowerShell exited (a process it started holds the pipe)."""
    assert POWERSHELL is not None
    process = subprocess.Popen(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    stdout = process.stdout
    assert stdout is not None
    chunks: list[bytes] = []
    reader = threading.Thread(target=lambda: chunks.append(stdout.read()), daemon=True)
    reader.start()
    code = process.wait(timeout=120)
    reader.join(limit)
    return code, chunks[0].decode(errors="replace") if chunks else None


def kill_recorded_tree(pid_file: Path) -> None:
    if pid_file.exists():
        subprocess.run(["taskkill", "/PID", pid_file.read_text().strip(), "/T", "/F"], capture_output=True)


PING = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "PING.EXE"


@windows_only
def test_a_detached_service_never_holds_the_output_pipe_of_the_script(tmp_path: Path):
    """A service started with Start-Process inherited the script's output pipe and kept it open, so a
    program reading start_mlops.ps1's output waited until the services stopped. Start-DetachedProcess
    starts it through ShellExecute, which passes no handles on, and cmd.exe writes its output to the logs."""
    out, err, pid_file = tmp_path / "service.out.log", tmp_path / "service.err.log", tmp_path / "pid.txt"
    command = (
        f". '{SCRIPTS / 'mlops_services.ps1'}'; "
        f"$p = Start-DetachedProcess '{PING}' @('-n', '30', '127.0.0.1') '{out}' '{err}'; "
        f"Set-Content -Path '{pid_file}' -Value $p.Id; Write-Output 'started'"
    )
    try:
        code, output = run_captured(command)

        assert code == 0
        assert output is not None, "the started program holds the pipe that reads the script's output"
        assert "started" in output
        deadline = time.monotonic() + 15
        while "127.0.0.1" not in (out.read_text(errors="replace") if out.exists() else "") and time.monotonic() < deadline:
            time.sleep(0.2)
        assert "127.0.0.1" in out.read_text(errors="replace"), "the program's output did not reach its log"
    finally:
        kill_recorded_tree(pid_file)


@windows_only
def test_a_detached_program_reports_its_exit_code_and_writes_both_logs(tmp_path: Path):
    """start_mlops.ps1 reports "exited with code N" for a service that stops at once: cmd.exe passes it on."""
    script = tmp_path / "stops.py"
    script.write_text("import sys\nprint('to stdout')\nprint('to stderr', file=sys.stderr)\nsys.exit(7)\n", encoding="ascii")
    out, err = tmp_path / "stops.out.log", tmp_path / "stops.err.log"
    command = (
        f"$ErrorActionPreference = 'Stop'; . '{SCRIPTS / 'mlops_services.ps1'}'; "
        f"$p = Start-DetachedProcess '{sys.executable}' @('{script}') '{out}' '{err}'; "
        "if (-not $p.WaitForExit(60000)) { exit 99 }; exit $p.ExitCode"
    )

    code, _ = run_captured(command)

    assert code == 7
    assert out.read_text().strip() == "to stdout"
    assert err.read_text().strip() == "to stderr"


@windows_only
def test_a_detached_program_refuses_characters_cmd_would_change(tmp_path: Path):
    command = (
        f". '{SCRIPTS / 'mlops_services.ps1'}'; "
        f"try {{ $null = Start-DetachedProcess '{PING}' @('100%') '{tmp_path / 'o.log'}' '{tmp_path / 'e.log'}'; exit 0 }} "
        "catch { Write-Output $_.Exception.Message; exit 3 }"
    )

    code, output = run_captured(command)

    assert code == 3
    assert output is not None and "percent sign" in output


@windows_only
def test_a_script_run_detached_returns_its_result_and_leaves_no_pipe_open(tmp_path: Path):
    """local_postgres.ps1 start leaves postgres.exe running through pg_ctl and cmd.exe; that chain held the
    pipe too. Run through Invoke-DetachedScript it cannot, and its output and errors reach the log."""
    pid_file = tmp_path / "pid.txt"
    starter = tmp_path / "starter.ps1"
    starter.write_text(
        "param([string]$Mode)\n"
        f"$p = Start-Process -FilePath '{PING}' -ArgumentList '-n 30 127.0.0.1' -NoNewWindow -PassThru "
        f"-RedirectStandardOutput '{tmp_path / 'ping.out'}' -RedirectStandardError '{tmp_path / 'ping.err'}'\n"
        f"Set-Content -Path '{pid_file}' -Value $p.Id\n"
        "Write-Host \"server started ($Mode)\"\n"
        "if ($Mode -eq 'fail') { throw 'simulated failure' }\n",
        encoding="ascii",
    )
    for mode, expected_code, expected_text in (("ok", 0, "server started (ok)"), ("fail", 1, "simulated failure")):
        log = tmp_path / f"{mode}.log"
        command = (
            f"$ErrorActionPreference = 'Stop'; . '{SCRIPTS / 'mlops_services.ps1'}'; "
            f"$code = Invoke-DetachedScript '{starter}' @('{mode}') '{log}' 60; Write-Output \"exit $code\""
        )
        try:
            code, output = run_captured(command)

            assert code == 0
            assert output is not None, f"{mode}: the server started by the script holds the pipe"
            assert f"exit {expected_code}" in output
            assert expected_text in log.read_text(encoding="utf-8-sig")
        finally:
            kill_recorded_tree(pid_file)


@windows_only
def test_stop_is_safe_to_repeat_when_nothing_runs(project: Path):
    for _ in range(2):
        result = run_script(project, "stop_mlops.ps1", "-KeepPostgres")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "nothing to stop" in result.stdout


@windows_only
def test_start_explains_a_missing_virtual_environment(project: Path):
    result = run_script(project, "start_mlops.ps1")

    assert result.returncode == 1
    assert "Virtual environment not found" in result.stdout
    assert list((project / ".run").iterdir()) == []  # nothing was started or recorded
