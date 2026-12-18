"""Independent LSUI extension. Run with the same command to resume after interruption."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import common

D = 'LSUI'
common.TRAIN = (D,)
common.SPEC = {D: common.read(Path('weights/fixed4/protocol.json'))[D]}
common.WORK = WORK = Path('runs_v3/ccmnet_lsui_20261218')
common.REPORT = REPORT = Path('reports/ccmnet_lsui_20261218')
RUN = WORK / D


def worker(stage):
    if stage == 'prepare':
        from prepare import prepare
        prepare(D)
    elif stage == 'train':
        from train_domain import train
        train(D)
    elif stage == 'test':
        from test_domain import evaluate
        evaluate(D)
    elif stage == 'package':
        from package_lsui import package
        package()
    else:
        raise ValueError(stage)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with (WORK/'lock').open('a+b') as lock:
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                print('Keep-awake unavailable', flush=True)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            fail = WORK/'failure.json'
            if fail.exists():
                fail.rename(WORK/f'failure_{time.time_ns()}.json')
            for stage,flag in [('prepare',WORK/'cache'/D/'verified.json'),
                               ('train',RUN/'selection.json'),('test',RUN/'evaluation.json'),
                               ('package',WORK/'packaged.json')]:
                if flag.exists():
                    continue
                with (RUN/(stage+'.log')).open('a',encoding='utf8') as log:
                    child = subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),stage],
                                             stdout=log,stderr=subprocess.STDOUT)
                    state = dict(stage=stage,domain=D,pid=os.getpid(),child=child.pid,started=time.time())
                    common.save(WORK/'state.json',state)
                    print(state,flush=True)
                    if child.wait() or not flag.exists():
                        raise RuntimeError(f'{stage} failed, see {stage}.log')
            common.save(WORK/'state.json',dict(stage='packaged',finished=time.time()))
        except BaseException:
            common.save(WORK/'failure.json',dict(time=time.time(),error=traceback.format_exc()))
            raise
        finally:
            if os.name=='nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if len(sys.argv)==1:
        main()
    else:
        worker(sys.argv[1])
