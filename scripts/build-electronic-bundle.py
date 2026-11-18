"""Produce a minimal auditable source package, without training data or GUI assets."""
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'artifacts/electronic-v1/ovis-electronic-v1.zip'
    files = {p.relative_to(root).as_posix(): p for p in (root/'simulation/electronic').glob('*.py')}
    for name in ('simulation/__init__.py', 'README.md', 'docs/electronic-life.md', 'docs/electronic-vm.md',
                 'docs/electronic-comparison.md', 'scripts/install-electronic-comparison.sh',
                 'scripts/electronic-study-report.py', 'scripts/electronic-assay.py',
                 'scripts/electronic-morphology-report.py', 'scripts/install-electronic-large.sh',
                 'scripts/electronic.sh', 'scripts/electronic.ps1', 'scripts/electronic-preflight.py',
                 'scripts/electronic-verify.py', 'scripts/install-electronic-service.sh',
                 'scripts/electronic-tui-smoke.py', 'scripts/electronic-vm-restart-check.py',
                 'scripts/watch-vm.ps1'):
        files[name] = root / name
    files['tests/test_electronic.py'] = root / 'simulation/tests/test_electronic.py'
    files['tests/test_observation.py'] = root / 'simulation/tests/test_observation.py'
    for p in (root/'configs/electronic').glob('*.json'):
        files[p.relative_to(root).as_posix()] = p
    for p in (root/'artifacts/electronic-v1/fixtures').glob('*.json'):
        files['fixtures/'+p.name] = p
    if 'fixtures/restore.json' not in files:
        raise RuntimeError('run electronic-evidence.py first to produce a cross-platform fixture')
    payloads = {name:p.read_bytes() for name,p in files.items()}
    payloads['requirements.txt'] = b'psutil>=5.9,<8\n'
    payloads['requirements-test.txt'] = b'-r requirements.txt\npytest>=7.4\n'
    manifest = {name:hashlib.sha256(data).hexdigest() for name,data in sorted(payloads.items())}
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(payloads.items()):
            z.writestr(name,data)
        z.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix('.zip.sha256').write_text(digest+'  '+out.name+'\n',encoding='ascii')
    print(json.dumps({'path':str(out), 'bytes':out.stat().st_size, 'sha256':digest, 'files':len(payloads)},indent=2))


if __name__ == '__main__':
    main()
