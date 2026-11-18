"""Verify the real POSIX terminal application against an already-running world."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.tui import Reader


def main():
    import pty
    parser = argparse.ArgumentParser()
    parser.add_argument('--world', type=Path, required=True)
    args = parser.parse_args()
    reader = Reader(args.world)
    initial = reader.read()
    if initial['runtime']['status'] != 'running':
        raise RuntimeError('start the world before exercising terminal controls')
    master, slave = pty.openpty()
    import fcntl, struct, termios
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH',38,112,0,0))
    child = subprocess.Popen([sys.executable,'-m','simulation.electronic','watch','--world',str(args.world)],
                             stdin=slave,stdout=slave,stderr=slave,start_new_session=True)
    os.close(slave)
    capture = bytearray()
    def read_until(marker):
        start = len(capture)
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            if select.select([master],[],[],.2)[0]:
                capture.extend(os.read(master,65536))
                if marker in capture[start:]:
                    return
        raise AssertionError('terminal did not show '+repr(marker))
    def wait_status(status):
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            state=reader.read()
            if state['runtime']['status']==status:
                return state
            time.sleep(.1)
        raise AssertionError('control did not become '+status)
    result={}
    try:
        read_until(b'OVIS')
        os.write(master,b'2')
        read_until('程序 #'.encode())
        os.write(master,b'5')
        read_until('实测宿主资源'.encode())
        os.write(master,b'6')
        read_until('已观察到的遗传'.encode())
        os.write(master,b'3')
        read_until('祖先路径'.encode())
        os.write(master,b' ')
        paused=wait_status('paused')
        time.sleep(.3)
        assert reader.read()['metrics']['tick']==paused['metrics']['tick']
        # Wait until the viewer has observed the pause before toggling again.
        read_until('已暂停'.encode())
        os.write(master,b' ')
        wait_status('running')
        os.write(master,b'q')
        child.wait(timeout=5)
        assert child.returncode==0
        before=reader.read()['metrics']['tick']
        deadline=time.monotonic()+4
        while reader.read()['metrics']['tick']<=before and time.monotonic()<deadline:
            time.sleep(.2)
        after=reader.read()
        assert after['metrics']['tick']>before
        result={'pty_program_page':True,'pty_resource_page':True,'pty_heredity_page':True,
                'pty_ancestor_path':True,'keyboard_pause_resume':True,
                'viewer_detach_keeps_world_running':True, 'paused_tick':paused['metrics']['tick'],
                'after_detach_tick':after['metrics']['tick'], 'host':after['runtime']['host']}
        Path('vm-tui-capture.ansi').write_bytes(capture)
        print(json.dumps(result,indent=2))
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        os.close(master)
        reader.close()


if __name__=='__main__':
    main()
