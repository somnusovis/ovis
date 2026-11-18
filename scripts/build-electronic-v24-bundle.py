"""Build a separate v2.4 source bundle with an auditable SHA256 manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/electronic-v24/ovis-electronic-v24.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {
        path.relative_to(root).as_posix(): path
        for package in ("electronic_v23", "electronic_v24")
        for path in (root / "simulation" / package).glob("*.py")
    }
    for name in (
        "simulation/__init__.py",
        "simulation/tests/test_electronic_v24.py",
        "README.md",
        "configs/electronic-v23/vm-canary.json",
        "configs/electronic-v24/vm-canary.json",
        "scripts/electronic-v24.sh",
        "scripts/install-electronic-v24.sh",
        "scripts/electronic-v24-preflight.py",
        "scripts/electronic-v24-placement-study.py",
        "docs/electronic-v24.md",
        "studies/electronic-v24-growth/placement-20261003.json",
        "studies/electronic-v24-growth/placement-20261003.md",
    ):
        files[name] = root / name
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"v2.4 bundle files missing: {missing}")
    payloads = {name: path.read_bytes() for name, path in files.items()}
    payloads["requirements.txt"] = b"psutil>=5.9,<8\n"
    payloads["requirements-test.txt"] = b"-r requirements.txt\npytest>=7.4\n"
    manifest = {name: hashlib.sha256(data).hexdigest()
                for name, data in sorted(payloads.items())}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads.items()):
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS.json",
                         json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(
        f"{digest}  {output.name}\n", encoding="ascii")
    print(json.dumps({"path": str(output), "bytes": output.stat().st_size,
                      "sha256": digest, "files": len(payloads)}, indent=2))


if __name__ == "__main__":
    main()
