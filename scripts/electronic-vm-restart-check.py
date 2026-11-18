"""Exercise the deployed systemd service's exact restart continuity, then resume."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.core import World
from simulation.electronic.tui import Reader, request


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--service', default='ovis-electronic.service')
    args=parser.parse_args()
    reader=Reader(args.world)
    def command(action):
        rid=request(args.world, action)
        until=time.monotonic()+10
        while time.monotonic()<until:
            row=reader.db.execute('SELECT status,result FROM requests WHERE id=?',(rid,)).fetchone()
            if row[0]=='done':
                return
            if row[0]!='pending':
                raise RuntimeError(str(row))
            time.sleep(.1)
        raise TimeoutError(action)
    command('pause')
    before=reader.read()
    if not args.service.endswith('.service') or '/' in args.service:
        raise ValueError('service must be a systemd service unit name')
    subprocess.run(['systemctl','--user','stop',args.service],check=True)
    subprocess.run(['systemctl','--user','start',args.service],check=True)
    until=time.monotonic()+10
    while time.monotonic()<until:
        state=reader.read()
        if state['runtime']['pid']!=before['runtime']['pid'] and state['metrics']['tick']>before['metrics']['tick']:
            break
        time.sleep(.1)
    else:
        raise AssertionError('restarted service did not advance')
    command('pause')
    after=reader.read()
    expected=World.restore(before['snapshot'])
    for _ in range(after['metrics']['tick']-before['metrics']['tick']):
        expected.step()
        expected.drain_events()
    match=expected.fingerprint()==after['fingerprint']
    result={'service':args.service,'before_tick':before['metrics']['tick'],'after_tick':after['metrics']['tick'],
            'old_pid':before['runtime']['pid'],'new_pid':after['runtime']['pid'],
            'expected_fingerprint':expected.fingerprint(),'actual_fingerprint':after['fingerprint'],
            'exact_continuation_match':match}
    command('resume')
    reader.close()
    print(json.dumps(result,indent=2))
    if not match:
        raise AssertionError('restart altered world dynamics')


if __name__=='__main__':
    main()
