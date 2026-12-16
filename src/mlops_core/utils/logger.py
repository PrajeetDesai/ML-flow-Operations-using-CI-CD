"""Logging setup.

Library modules only call ``get_logger(__name__)``. Entry points (scripts, the API)
call ``configure_logging()`` once to attach a console handler and, optionally, a log file.
"""

from __future__ import annotations

import codecs
import io
import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_NEVER_RAISING_ERROR_HANDLERS = frozenset({"replace", "backslashreplace", "xmlcharrefreplace", "namereplace", "ignore"})


class _ConsoleHandler(logging.StreamHandler):
    """Marker subclass so repeated configure_logging() calls do not add duplicate handlers."""


class _FileHandler(logging.FileHandler):
    """Marker subclass for log files added by configure_logging()."""


def make_console_output_safe(streams: tuple[object, ...] | None = None) -> None:
    """Print characters the console encoding lacks as '?' instead of raising UnicodeEncodeError.

    On Windows, output redirected to a file or pipe (``dvc repro > run.log``, a scheduled task)
    uses the ANSI code page, cp1252. MLflow prints emoji when a run ends ("View run ... at:"), which
    cp1252 cannot encode: the run would stay RUNNING on the server and training would fail.
    UTF-8 streams (Linux, Docker with PYTHONUTF8=1) are left alone, and so are streams whose error
    handler already never raises. 'strict' and 'surrogateescape' (Python's choice in some shells)
    both raise for an emoji.
    """
    for stream in streams if streams is not None else (sys.stdout, sys.stderr):
        if not isinstance(stream, io.TextIOWrapper) or stream.errors in _NEVER_RAISING_ERROR_HANDLERS:
            continue
        try:
            is_utf8 = codecs.lookup(stream.encoding).name == "utf-8"
        except LookupError:
            is_utf8 = False
        if not is_utf8:
            stream.reconfigure(errors="replace")


def configure_logging(level: str | int = "INFO", log_file: str | Path | None = None) -> None:
    """Make console output encoding-safe, then attach a console handler (once) and an optional
    UTF-8 log file (once per file)."""
    make_console_output_safe()
    root = logging.getLogger()
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    if not any(isinstance(handler, _ConsoleHandler) for handler in root.handlers):
        console = _ConsoleHandler()
        console.setFormatter(formatter)
        root.addHandler(console)

    if log_file is not None:
        log_path = Path(log_file).resolve()
        already_attached = any(
            isinstance(handler, _FileHandler) and Path(handler.baseFilename) == log_path
            for handler in root.handlers
        )
        if not already_attached:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = _FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)

    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
