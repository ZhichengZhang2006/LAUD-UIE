"""Run from the server project root, using the existing HVI Conda environment."""
from prepare import *
import sys, os, fcntl, subprocess, time, tarfile, traceback, math, csv
CODE=Path(__file__).resolve().parent
ENV=dict(os.environ,MKL_NUM_THREADS='3',OMP_NUM_THREADS='3',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')

def archive(path):
    files={f.relative_to(path).as_posix():sha(f) for f in path.rglob('*') if f.is_file()}
    target=STUDY/(path.name+'.tar')
    with tarfile.open(target.with_suffix('.part'),'w') as t:
        t.add(path,arcname=path.name)
    target.with_suffix('.part').replace(target)
    save(target.with_suffix('.verified.json'),dict(sha256=sha(target),files=files))

def run():
    STUDY.mkdir(exist_ok=True,parents=True)
    lock=(STUDY/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('DATA_VERIFIED').exists()
    assert sha(Path('dft.py'))=='bedfc782d43bb7665a47fda9639cbdf1f700f7590b6555346580d1e42fb2c0a1'
    prepare()
    ref=read(BASE/'UIEB/WA-Full/config.json')
    status=dict(complete=[],failures={},started=time.time(),python=sys.executable)
    def update(**kw):
        status.update(**kw,updated=time.time())
        save(STUDY/'status.json',status)
        print(time.ctime(),kw,flush=True)
    for a in TRAIN:
        out=STUDY/'UIEB'/a
        out.mkdir(parents=True,exist_ok=True)
        def execute(stage,cmd):
            update(arm=a,stage=stage)
            with (out/(stage+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-B','-u',*map(str,cmd)],env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            if not (out/'COMPLETE').exists():
                if (out/'last.pt').exists():
                    raise RuntimeError('Existing partial training requires explicit inspection')
                execute('train',[CODE/'queue_train.py','one','--domain','UIEB','--version','v3.0','--arm',a,
                           '--manifest-dir','manifests_v3','--output',out,'--epochs',150,'--seed',42,
                           '--batch-size',4,'--grad-accum',2,'--eval-every',10,'--amp','--cudagraph'])
            cfg=read(out/'config.json')
            assert cfg['arm']==a and cfg['model_config']==dict(ref['model_config'],internal=a)
            assert all(cfg[k]==ref[k] for k in ref if k not in ('arm','model_config','efficiency'))
            t=read(out/'summary.json')
            assert len(read(out/'train_history.json'))==150 and len(read(out/'val_history.json'))==15
            assert sha(out/'best.pt')==sha(out/'candidates'/f"epoch_{t['selected_epoch']:04d}.pt")
            if not (out/'eval/summary.json').exists():
                execute('eval',[SRC/'eval_v3.py','--domain','UIEB','--checkpoint',out/'best.pt',
                          '--manifest','manifests_v3/UIEB/test.csv','--output',out/'eval','--save-images',89])
            ev=read(out/'eval/summary.json')
            assert ev['arm']==a and ev['n']==89 and ev['checkpoint_sha256']==sha(out/'best.pt')
            assert len(list((out/'eval/images').glob('*.png')))==89
            update(arm=a,stage='archive')
            archive(out)
            status['complete'].append(a)
            update(arm=a,stage='verified')
        except Exception:
            status['failures'][a]=traceback.format_exc()
            traceback.print_exc()
            update(arm=a,stage='error')
            if len(status['failures'])>=2:break
    update(stage='failed' if status['failures'] else 'complete')

if __name__=='__main__':
    if sys.argv[1:2]==['one']:
        import runpy
        sys.argv.pop(1)
        sys.path.insert(0,str(SRC.resolve()))
        import train_v3, losses_v3, torch
        assert Path(train_v3.__file__).parent==SRC.resolve()
        assert Path(losses_v3.__file__).parent==SRC.resolve()
        print(torch.__version__,torch.cuda.get_device_name(),sys.argv,flush=True)
        runpy.run_path('dft.py',run_name='__main__')
    else:
        run()
