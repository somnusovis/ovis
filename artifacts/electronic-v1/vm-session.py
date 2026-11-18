"""Ephemeral authenticated deployment channel. Password only lives in memory."""
import getpass
import json
from pathlib import Path
import sys

import paramiko

sys.stdout.reconfigure(encoding='utf-8')
client = paramiko.SSHClient()
client.load_system_host_keys()
client.set_missing_host_key_policy(paramiko.RejectPolicy())
password = getpass.getpass('VM password: ')
client.connect('<vm-host>', username='<vm-user>', password=password,
               look_for_keys=False, allow_agent=False, timeout=10)
del password
client.get_transport().set_keepalive(20)
print('CONNECTED. JSON operations: run / put / get / close', flush=True)
try:
    for line in sys.stdin:
        try:
            item = json.loads(line)
            op = item['op']
            if op == 'close':
                break
            if op == 'run':
                stdin, stdout, stderr = client.exec_command(item['command'], timeout=120)
                stdin.close()
                out, err = stdout.read().decode('utf-8', errors='replace'), stderr.read().decode('utf-8', errors='replace')
                print(json.dumps({'exit':stdout.channel.recv_exit_status(), 'stdout':out, 'stderr':err},ensure_ascii=False), flush=True)
            elif op in ('put','get'):
                with client.open_sftp() as sftp:
                    if op == 'put':
                        sftp.put(item['local'], item['remote'])
                    else:
                        sftp.get(item['remote'], item['local'])
                print(json.dumps({'transferred':op,'path':item['remote']}),flush=True)
            else:
                raise ValueError('unknown operation')
        except Exception as exc:
            print(json.dumps({'error':f'{type(exc).__name__}: {exc}'}),flush=True)
finally:
    client.close()
