"""Build the project's versioned release ZIP: the source files under version control, plus a manifest.

Usage (from the project root):
    python scripts/build_release.py                       # local build, written to dist/
    python scripts/build_release.py --build ci.42.1a2b3c4 # what CI does (run number + commit)

The archive holds every file Git tracks, or would track (``git ls-files --cached --others
--exclude-standard``), so ignored files are never packed: .env, .dvc/config.local, data, models,
logs, the virtual environment. Datasets and models are not part of the release: they are versioned
with DVC (``dvc pull`` or ``dvc repro``) and the MLflow registry.

The build is reproducible: entries are sorted and get a fixed timestamp and permissions, so the
same files always give a byte-identical ZIP (and the same SHA-256).

Outputs in --output (default dist/):
    <name>-<version>+<build>.zip          the release, with RELEASE.json at its root
    <name>-<version>+<build>.zip.sha256   its checksum (sha256sum format; Get-FileHash agrees)

RELEASE.json records the name, version, build, commit and the SHA-256 of every file.

Exit codes: 0 built, 1 a file that must never be released is among the files, 2 usage/Git error.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NAME = "end-to-end-mlops"
VERSION_FILE = PROJECT_ROOT / "src" / "mlops_core" / "__init__.py"
FIXED_TIMESTAMP = (1980, 1, 1, 0, 0, 0)  # earliest ZIP date: the archive does not depend on build time
MANIFEST = "RELEASE.json"

# Never in a release, even if Git were told to track them: secrets and machine-specific settings.
FORBIDDEN = (
    ".env", "*/.env", ".env.*", "*.env.local", ".dvc/config.local", ".dvc/cache/*", ".venv/*",
    "*.pem", "*.key", "*.pfx", "*.p12", "id_rsa*", "*.kdbx", "credentials*.json", "secrets*.*",
)
ALLOWED = (".env.example",)  # matches .env.* but holds placeholders only


def project_version() -> str:
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', VERSION_FILE.read_text(encoding="utf-8"), re.M)
    if not match:
        raise ValueError(f"No __version__ in {VERSION_FILE}")
    return match.group(1)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, encoding="utf-8"
    ).stdout


def release_files() -> list[str]:
    """Files Git tracks or would track, as sorted POSIX paths (existing files only)."""
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split("\0")
    return sorted({path for path in listed if path and (PROJECT_ROOT / path).is_file()})


def forbidden(paths: Sequence[str]) -> list[str]:
    return [
        path for path in paths
        if path not in ALLOWED and any(fnmatch.fnmatch(path, pattern) for pattern in FORBIDDEN)
    ]


def commit() -> str | None:
    try:
        return git("rev-parse", "HEAD").strip() or None
    except subprocess.CalledProcessError:
        return None  # a repository without commits yet


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(output_dir: Path, build_id: str) -> Path:
    """Write the release ZIP and its .sha256 file; returns the ZIP's path."""
    version = project_version()
    files = release_files()
    blocked = forbidden(files)
    if blocked:
        raise PermissionError(f"refusing to release secret or machine-specific files: {', '.join(blocked)}")

    stem = f"{NAME}-{version}+{build_id}"
    contents = {path: (PROJECT_ROOT / path).read_bytes() for path in files}
    manifest = {
        "name": NAME,
        "version": version,
        "build": build_id,
        "commit": commit(),
        "python": ">=3.11 (tested with 3.12)",
        "files": {path: sha256(data) for path, data in contents.items()},
    }
    contents[MANIFEST] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"{stem}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(contents):
            entry = zipfile.ZipInfo(f"{stem}/{path}", date_time=FIXED_TIMESTAMP)
            entry.external_attr = 0o644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3  # Unix: the same bytes whichever OS builds it
            zf.writestr(entry, contents[path])

    digest = sha256(archive.read_bytes())
    checksum = output_dir / f"{archive.name}.sha256"
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="utf-8", newline="\n")
    return archive


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the versioned release ZIP of the project.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "dist", help="output folder (default dist/)")
    parser.add_argument("--build", default="local", help="build identifier, e.g. ci.<run number>.<commit> (default local)")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.]*", args.build):
        print(f"--build may contain only letters, digits and dots: {args.build!r}", file=sys.stderr)
        return 2
    try:
        archive = build(args.output.resolve(), args.build)
    except PermissionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    with zipfile.ZipFile(archive) as zf:
        count = len(zf.namelist())
    digest = (archive.parent / f"{archive.name}.sha256").read_text(encoding="utf-8").split()[0]
    print(f"Built {archive.name}: {count} files ({count - 1} project files + {MANIFEST}), {archive.stat().st_size:,} bytes")
    print(f"SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
