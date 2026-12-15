"""Run the two isolated loss experiments on the existing HVI server from the v3.0 root."""
from pathlib import Path
import os, sys, json, subprocess, fcntl, hashlib, time, tarfile, traceback

here=Path(__file__).resolve().parent
root=Path('runs_v3/ablation_v30')
base=root/'UIEB/WA-Full'
dest=root/'loss_study'
env=dict(os.environ,OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',PYTHONDONTWRITEBYTECODE='1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def run():
    dest.mkdir(exist_ok=True)
    lock=(dest/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected=read(base/'config.json')
    assert Path('DATA_VERIFIED').exists() and sha(Path('dft.py'))=='bedfc782d43bb7665a47fda9639cbdf1f700f7590b6555346580d1e42fb2c0a1'
    for key,v in expected['manifest_sha256'].items():
        assert sha(Path('manifests_v3/UIEB')/(key+'.csv'))==v
    for f in ('model_v3.py','data_v3.py','metrics_v3.py','eval_v3.py'):
        assert sha(here/f)==sha(root/'source'/f)
    def status(stage):
        print(time.ctime(),preset,stage,flush=True)
        f=dest/'state.tmp'
        f.write_text(json.dumps(dict(preset=preset,stage=stage,time=time.time())))
        f.replace(dest/'state.json')
    for preset in ('no-tv','compact'):
        folder=dest/preset
        folder.mkdir(exist_ok=True)
        def execute(stage,cmd):
            status(stage)
            with (folder/(stage+'.log')).open('a') as f:
                subprocess.run([sys.executable,'-B','-u',*map(str,cmd)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        try:
            if not (folder/'COMPLETE').exists():
                assert not (folder/'last.pt').exists()
                execute('train',[here/'run.py','train','--version','v3.0','--arm','WA-Full','--loss',preset,
                    '--domain','UIEB','--manifest-dir','manifests_v3','--output',folder,'--epochs',150,
                    '--batch-size',4,'--grad-accum',2,'--seed',42,'--eval-every',10,'--amp','--cudagraph'])
            cfg=read(folder/'config.json')
            assert all(cfg[k]==v for k,v in expected.items() if k not in ('loss_config','efficiency'))
            target=dict(expected['loss_config'],tv_weight=0.,charb_on_raw=False)
            if preset=='compact':
                target.update(mse_weight=0.,fft_weight=0.,lab_weight=0.,range_weight=0.,charb_on_raw=True)
            assert cfg['loss_config']==target
            if not (folder/'eval/summary.json').exists():
                execute('eval',[here/'eval_v3.py','--domain','UIEB','--checkpoint',folder/'best.pt','--manifest','manifests_v3/UIEB/test.csv','--output',folder/'eval','--save-images',89])
            status('pack')
            archive=dest/(preset+'.tar')
            with tarfile.open(archive,'w') as t:t.add(folder,arcname=preset)
            info={'archive':sha(archive),'files':{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file()}}
            tmp=dest/'hash.tmp'; tmp.write_text(json.dumps(info));tmp.replace(dest/(preset+'.json'))
        except Exception:
            status('failed')
            raise
    status('complete')

if __name__=='__main__':
    if sys.argv[1:2]==['train']:
        import runpy, train_v3, losses_v3
        sys.argv.pop(1)
        if sys.argv[sys.argv.index('--loss')+1]=='no-tv':
            runpy.run_path('dft.py',run_name='__main__')
        else:
            train_v3.main()
    else:
        run()
