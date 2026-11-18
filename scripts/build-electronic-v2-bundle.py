"""Build an auditable v2-only source bundle with per-file SHA256 values."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/electronic-v2/ovis-electronic-v2.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {
        path.relative_to(root).as_posix(): path
        for path in (root / "simulation/electronic_v2").glob("*.py")
    }
    for name in (
        "simulation/__init__.py",
        "simulation/tests/test_electronic_v2.py",
        "simulation/tests/test_electronic_v2_growth.py",
        "simulation/tests/test_electronic_v2_insertion_trace.py",
        "simulation/tests/test_electronic_v2_ablation.py",
        "README.md",
        "docs/electronic-v2.md",
        "docs/electronic-v2-design.md",
        "configs/electronic-v2/vm-canary.json",
        "scripts/electronic-v2.sh",
        "scripts/electronic-v2.ps1",
        "scripts/watch-vm-v2.ps1",
        "scripts/electronic-v2-preflight.py",
        "scripts/electronic-v2-verify.py",
        "scripts/electronic-v2-growth-check.py",
        "scripts/electronic-v2-insertion-ablation.py",
        "scripts/electronic-v2-morphology-report.py",
        "scripts/install-electronic-v2.sh",
    ):
        files[name] = root / name
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"v2 bundle files missing: {missing}")
    payloads = {name: path.read_bytes() for name, path in files.items()}
    payloads["requirements.txt"] = b"psutil>=5.9,<8\n"
    payloads["requirements-test.txt"] = b"-r requirements.txt\npytest>=7.4\n"
    manifest = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in sorted(payloads.items())
    }
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads.items()):
            archive.writestr(name, data)
        archive.writestr(
            "SHA256SUMS.json",
            json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
        )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(
        f"{digest}  {output.name}\n", encoding="ascii"
    )
    print(json.dumps({
        "path": str(output), "bytes": output.stat().st_size,
        "sha256": digest, "files": len(payloads),
    }, indent=2))


if __name__ == "__main__":
    main()
