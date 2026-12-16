"""Console output must never crash an entry point because of a character the console cannot encode."""

import io
import os
import subprocess
import sys

import pytest

from mlops_core.utils.logger import make_console_output_safe

# What MLflow prints when a run ends against a tracking server.
MLFLOW_RUN_LINE = "\U0001f3c3 View run wine-training at: http://127.0.0.1:5000/#/experiments/1/runs/abc"


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_unencodable_characters_become_question_marks_on_a_cp1252_stream(errors):
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", errors=errors)
    with pytest.raises(UnicodeEncodeError):
        stream.write(MLFLOW_RUN_LINE)
        stream.flush()

    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", errors=errors)
    make_console_output_safe((stream,))
    stream.write(MLFLOW_RUN_LINE + " café")
    stream.flush()

    assert stream.errors == "replace"
    assert buffer.getvalue().decode("cp1252") == "? View run wine-training at: http://127.0.0.1:5000/#/experiments/1/runs/abc café"


def test_utf8_and_non_text_streams_are_left_alone():
    utf8 = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    already_lenient = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
    not_a_wrapper = io.StringIO()

    make_console_output_safe((utf8, already_lenient, not_a_wrapper, None))

    assert utf8.errors == "strict"
    assert already_lenient.errors == "backslashreplace"


def _run_with_stdout_encoding(io_encoding: str, code: str) -> subprocess.CompletedProcess[bytes]:
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONUTF8", "PYTHONIOENCODING"}}
    env["PYTHONIOENCODING"] = io_encoding
    return subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, timeout=60, check=False)


# What a redirected stdout gets on Windows: cp1252 with 'strict', or 'surrogateescape' in some shells.
@pytest.mark.parametrize("io_encoding", ["cp1252", "cp1252:surrogateescape"])
def test_entry_point_survives_mlflow_emoji_on_a_redirected_cp1252_stdout(io_encoding):
    line = repr(MLFLOW_RUN_LINE)

    unprotected = _run_with_stdout_encoding(io_encoding, f"import sys; sys.stdout.write({line}); sys.stdout.flush()")
    assert unprotected.returncode != 0
    assert b"UnicodeEncodeError" in unprotected.stderr

    protected = _run_with_stdout_encoding(
        io_encoding,
        "import sys\n"
        "from mlops_core.utils.logger import configure_logging, get_logger\n"
        "configure_logging()\n"
        f"sys.stdout.write({line} + '\\n'); sys.stdout.flush()\n"
        f"get_logger('check').warning({line})\n"
    )
    assert protected.returncode == 0, protected.stderr.decode("cp1252", "replace")
    assert protected.stdout.replace(b"\r\n", b"\n") == b"? View run wine-training at: http://127.0.0.1:5000/#/experiments/1/runs/abc\n"
    # Python's stderr already escapes what it cannot encode (errors="backslashreplace"); it is left alone.
    assert b"\\U0001f3c3 View run wine-training" in protected.stderr
    assert b"Logging error" not in protected.stderr
