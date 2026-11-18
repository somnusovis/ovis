"""Build a deployable OVIS v3 bundle (source + configs + docs + tests).

Mirror of the v24 bundle discipline: verify outer SHA256 on the target,
extract into a fresh directory, run `cargo test --workspace --offline` and
the ucanary preflight there before any experiment.  Never touches VM worlds.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/ovis-v3"
BUNDLE = OUT / "ovis-v3-src.zip"

INCLUDE_DIRS = [
    "ovis-v3/crates",
    "configs/v3",
    "docs/v3",
    "analysis",
]
INCLUDE_FILES = [
    "ovis-v3/Cargo.toml",
    "docs/v3/final-report.md",
]
EXCLUDE_PARTS = {"target", "__pycache__", ".git"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if BUNDLE.exists():
        BUNDLE.unlink()
    files = []
    for d in INCLUDE_DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_dir():
                continue
            if any(part in EXCLUDE_PARTS for part in path.parts):
                continue
            files.append(path)
    for f in INCLUDE_FILES:
        path = ROOT / f
        if path.is_file():
            files.append(path)

    sums = {}
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            arc = path.relative_to(ROOT).as_posix()
            z.write(path, arc)
            sums[arc] = sha256(path)
        z.writestr("SHA256SUMS.json", json.dumps(sums, indent=1, sort_keys=True))
        z.writestr(
            "DEPLOY.txt",
            "OVIS v3 source bundle.\n"
            "1) verify outer sha256\n"
            "2) unzip into a NEW directory\n"
            "3) cargo test --workspace --offline\n"
            "4) ovis-v3 ucanary preflight --config configs/v3/understanding-canary.json\n"
            "VM worlds are never touched by deployment.\n",
        )
    digest = sha256(BUNDLE)
    (OUT / "ovis-v3-src.zip.sha256").write_text(f"{digest}  ovis-v3-src.zip\n", encoding="ascii")
    print(f"bundle: {BUNDLE}")
    print(f"files:  {len(files)}")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
