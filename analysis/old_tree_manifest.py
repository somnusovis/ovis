"""Phase-0 protection manifest for legacy OVIS trees.

Produces two files under ``studies/v3-baseline/``:

* ``source-sha256-<date>.json``  - full SHA256 of every file in the legacy
  source trees (code, configs, docs, scripts).  Re-run after v3 work and diff
  to prove nothing legacy was modified.
* ``data-manifest-<date>.json``  - path/size/mtime listing for the large data
  directories (full hashing of ~2.5 GB is skipped by design; world databases
  additionally carry their own in-DB identity which the stores verify on open).

Analysis-only script; it never writes inside the scanned trees.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCE_TREES = [
    "simulation",
    "life",
    "ldm",
    "dataset_generator",
    "bridge",
    "soft_environment",
    "configs",
    "scripts",
    "docs",
]
SOURCE_ROOT_FILES = [
    "AGENTS.md",
    "README.md",
    "pyproject.toml",
    ".digital-organism-py",
]
DATA_TREES = ["runs", "data", "data_v2", "data_v3_mine", "artifacts"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".tmp_pytest_cache", ".zcode", ".git"}


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def iter_files(tree: Path):
    for path in sorted(tree.rglob("*")):
        if path.is_dir():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


def main() -> int:
    stamp = time.strftime("%Y%m%d")
    source_manifest = {}
    for name in SOURCE_TREES:
        tree = ROOT / name
        if not tree.is_dir():
            continue
        for path in iter_files(tree):
            source_manifest[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
    for name in SOURCE_ROOT_FILES:
        path = ROOT / name
        if path.is_file():
            source_manifest[name] = sha256(path)

    data_manifest = {}
    for name in DATA_TREES:
        tree = ROOT / name
        if not tree.is_dir():
            continue
        for path in iter_files(tree):
            stat = path.stat()
            data_manifest[str(path.relative_to(ROOT)).replace("\\", "/")] = {
                "bytes": stat.st_size,
                "mtime": stat.st_mtime,
            }

    source_path = ROOT / f"studies/v3-baseline/source-sha256-{stamp}.json"
    data_path = ROOT / f"studies/v3-baseline/data-manifest-{stamp}.json"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": platform.python_version(),
        "file_count": len(source_manifest),
        "files": source_manifest,
    }
    source_path.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    data_path.write_text(
        json.dumps(
            {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "file_count": len(data_manifest), "files": data_manifest},
            indent=1, ensure_ascii=False, sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"source files hashed: {len(source_manifest)} -> {source_path}")
    print(f"data files listed:   {len(data_manifest)} -> {data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
