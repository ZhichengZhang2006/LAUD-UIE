"""Run from the project root. Repeating this command resumes an interrupted run."""
import ctypes
import os
import subprocess
import sys
import time
import traceback
from common import HERE, TRAIN, WORK, save

WORK.mkdir(parents=True,exist_ok=True)


def execute(script,d=None):
    stage=script.removesuffix('.py')
    where=WORK/d if d else WORK
    where.mkdir(exist_ok=True,parents=True)
    with (where/f'{stage}.log').open('a',encoding='utf8') as log:
        cmd=[sys.executable,'-Bu',str(HERE/script)]+([d] if d else [])
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        state=dict(stage=stage,domain=d,pid=os.getpid(),child=p.pid,started=time.time())
        save(WORK/'state.json',state)
        print(state,flush=True)
        rc=p.wait()
        if rc:
            raise RuntimeError(f'{script} {d} exit {rc}')


def main():
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    with (WORK/'lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                print('Windows keep-awake request failed',flush=True)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not all((WORK/'cache'/d/'verified.json').is_file() for d in TRAIN):
                execute('prepare.py')
            for d in TRAIN:
                if not (WORK/d/'selection.json').exists():
                    execute('train_domain.py',d)
                if not (WORK/d/'evaluation.json').exists():
                    execute('test_domain.py',d)
            execute('package.py')
            save(WORK/'state.json',dict(stage='packaged',finished=time.time()))
        except BaseException:
            save(WORK/'failure.json',dict(time=time.time(),error=traceback.format_exc()))
            raise
        finally:
            if os.name=='nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    main()
