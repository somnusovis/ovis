"""Apply the tested observer update on the VM without restarting the world."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

root = Path('/home/<vm-user>/ovis-electronic-v1')
stage = root / 'updates/observer-v2'
names = ['simulation/electronic/tui.py', 'simulation/electronic/__main__.py',
         'tests/test_electronic.py', 'scripts/electronic-tui-smoke.py',
         'docs/electronic-life.md', 'docs/electronic-vm.md']
with zipfile.ZipFile(root / 'source.latest.zip') as archive:
    original = json.loads(archive.read('SHA256SUMS.json'))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name in names:
    if digest(root / name) != original[name]:
        raise RuntimeError('Target differs from last deployment: ' + name)
    if not (stage / name).is_file():
        raise RuntimeError('Missing staged file: ' + name)
backup = stage / 'before-update'
backup.mkdir(exist_ok=False)
for name in names:
    (backup / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / name, backup / name)
changed = []
try:
    for name in names:
        target = root / name
        pending = target.with_name(target.name + '.observer-update')
        shutil.copy2(stage / name, pending)
        os.replace(pending, target)
        changed.append(name)
except BaseException:
    for name in reversed(changed):
        shutil.copy2(backup / name, root / name)
    raise
result = {'files': {name: digest(root / name) for name in names},
          'core_unchanged': digest(root / 'simulation/electronic/core.py') == original['simulation/electronic/core.py'],
          'world_restarted': False, 'backup': str(backup)}
(stage / 'deployment.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
