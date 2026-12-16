"""Turn pytest JUnit XML reports into a GitHub Actions job summary and failure annotations.

Usage (the CI workflow runs it after the tests, also when they failed):
    python .github/scripts/junit_summary.py --title "Tests (API)" junit.xml [more.xml ...]

* Job summary: counts, then each failed test with its message and the end of its traceback. Written
  to the file named by $GITHUB_STEP_SUMMARY, or printed when that is not set (running locally).
* Annotations: one ``::error`` line per failed test, pointing at the failing line, so the failure
  shows on the pull request's "Files changed" tab, and one ``::notice`` line with the totals, shown
  at the top of the run page (and readable through the API without logging in, unlike the logs).

Reports must be written with ``-o junit_family=xunit1`` (pytest's default family has no file and
line). The exit code is always 0: the test step has already failed the job when a test failed.
Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

MAX_ANNOTATIONS = 20  # GitHub shows at most 10 error annotations per step and 50 per job
TRACEBACK_LINES = 40
LOCATION = re.compile(r"^(?P<file>[\w./\\-]+\.py):(?P<line>\d+):", re.MULTILINE)


@dataclass
class Failure:
    test_id: str  # tests/test_api.py::test_predict_one_sample
    kind: str  # failure | error
    message: str
    details: str
    file: str | None
    line: int | None


@dataclass
class Results:
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    seconds: float = 0.0
    failures: list[Failure] | None = None

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors + self.skipped


def _location(case: ET.Element, details: str) -> tuple[str | None, int | None]:
    """The failing line: the last traceback frame in a test file, else the test's own line."""
    file = (case.get("file") or "").replace("\\", "/") or None
    frames = [(m["file"].replace("\\", "/"), int(m["line"])) for m in LOCATION.finditer(details)]
    in_tests = [frame for frame in frames if frame[0].startswith("tests/")]
    if in_tests:
        return in_tests[-1]
    if frames:
        return frames[-1]
    line = case.get("line")
    return file, int(line) + 1 if line is not None and line.isdigit() else None  # xunit1 lines are 0-based


def _test_id(case: ET.Element) -> str:
    file, name = case.get("file"), case.get("name", "?")
    if file:
        file = file.replace("\\", "/")  # pytest writes OS paths; CI runs on Linux, this keeps local runs alike
        return f"{file}::{name}"
    return f"{case.get('classname', '?')}::{name}"


def read_reports(paths: list[Path]) -> tuple[Results, list[str]]:
    """Combined results of the reports, and the problems with reports that could not be read."""
    results, problems = Results(failures=[]), []
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as exc:
            problems.append(f"{path}: {exc}")
            continue
        for suite in root.iter("testsuite"):
            results.seconds += float(suite.get("time", 0) or 0)
        for case in root.iter("testcase"):
            outcome = next((child for child in case if child.tag in ("failure", "error", "skipped")), None)
            if outcome is None:
                results.passed += 1
            elif outcome.tag == "skipped":
                results.skipped += 1
            else:
                details = (outcome.text or "").strip()
                file, line = _location(case, details)
                last_line = details.splitlines()[-1] if details else ""
                results.failures.append(
                    Failure(
                        test_id=_test_id(case),
                        kind=outcome.tag,
                        message=outcome.get("message") or last_line or "(no message)",
                        details=details,
                        file=file,
                        line=line,
                    )
                )
                if outcome.tag == "failure":
                    results.failed += 1
                else:
                    results.errors += 1
    return results, problems


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_data(text).replace(":", "%3A").replace(",", "%2C")


def annotations(results: Results, title: str) -> list[str]:
    lines = []
    for failure in (results.failures or [])[:MAX_ANNOTATIONS]:
        properties = [f"title={_escape_property(f'{title}: {failure.test_id}')}"]
        if failure.file:
            properties.insert(0, f"file={_escape_property(failure.file)}")
            if failure.line:
                properties.insert(1, f"line={failure.line}")
        lines.append(f"::error {','.join(properties)}::{_escape_data(failure.message[:1000])}")
    return lines


def totals(results: Results) -> str:
    return (
        f"{results.total} tests: {results.passed} passed, {results.failed} failed, "
        f"{results.errors} errored, {results.skipped} skipped"
    )


def summary(results: Results, title: str, problems: list[str]) -> str:
    bad = results.failed + results.errors
    if results.total == 0:
        status = "NO RESULTS: the tests did not run (see the failed step above)"
    elif bad:
        status = f"FAILED: {bad} of {results.total} tests"
    else:
        status = f"passed: all {results.passed} tests"
    lines = [
        f"### {title}: {status}",
        "",
        "| Passed | Failed | Errors | Skipped | Time |",
        "|---:|---:|---:|---:|---:|",
        f"| {results.passed} | {results.failed} | {results.errors} | {results.skipped} | {results.seconds:.0f} s |",
    ]
    for problem in problems:
        lines += ["", f"Report not readable: `{problem}`"]
    if results.failures:
        lines += ["", "#### Failed tests", ""]
        for failure in results.failures:
            where = f" ({failure.file}:{failure.line})" if failure.file and failure.line else ""
            tail = "\n".join(failure.details.splitlines()[-TRACEBACK_LINES:]).replace("```", "'''")
            lines += [
                "<details>",
                f"<summary><code>{failure.test_id}</code>{where}: {_html(failure.message[:300])}</summary>",
                "",
                "```text",
                tail or "(no traceback)",
                "```",
                "</details>",
                "",
            ]
    return "\n".join(lines) + "\n"


def _html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", " ")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--title", default="Tests", help="heading of the summary, e.g. the test group")
    parser.add_argument("reports", nargs="+", type=Path, help="JUnit XML files written by pytest")
    args = parser.parse_args(argv)

    existing = [path for path in args.reports if path.is_file()]
    results, problems = read_reports(existing)
    problems += [f"{path}: not found" for path in args.reports if not path.is_file()]

    for line in annotations(results, args.title):
        print(line)
    if results.total == 0:
        print(f"::warning title={_escape_property(args.title)}::No test results: the tests did not run")
    else:
        print(f"::notice title={_escape_property(args.title)}::{_escape_data(totals(results))}")

    text = summary(results, args.title, problems)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
