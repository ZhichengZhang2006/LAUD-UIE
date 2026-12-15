"""Run on the HVI host, from the root of the verified UIEB project."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

here = Path(__file__).resolve().parent
ladder = os.environ.get("UIEB_LOSS_LADDER") == "1"
folder = Path('runs_v3/ablation_v30') / ('loss_ladder' if ladder else 'loss_refine')
variants = (('adaptive-no-tv','adaptive-trio-lab','adaptive-trio','adaptive-pair',
             'pair','pixel','adaptive-five','five','adaptive-six','six')
            if ladder else ('trio', 'trio-strong', 'trio-lab'))

def select(rows, base):
    """Use only validation data to rank the prespecified variants."""
    def score(x):
        return x['PSNR'] + 40*x['SSIM'] - 15*x['LPIPS']
    eligible = [a for a,v in rows.items()
                if v['PSNR'] >= base['PSNR']-.15 and v['SSIM'] >= base['SSIM']-.002
                and v['LPIPS'] <= base['LPIPS']+.002]
    best = max(eligible or list(rows), key=lambda a:score(rows[a]))
    return dict(leader=best, qualified=eligible, scores={a:score(v) for a,v in rows.items()},
                baseline_score=score(base), val=rows)

def main():
    import fcntl
    from run import base, root, env, sha, read
    folder.mkdir(exist_ok=True)
    lock = (folder/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg = read(base/'config.json')
    assert Path('DATA_VERIFIED').exists()
    for k,v in cfg['manifest_sha256'].items():
        assert sha(Path('manifests_v3/UIEB')/(k+'.csv')) == v
    for f in ('model_v3.py','data_v3.py','metrics_v3.py','eval_v3.py'):
        assert sha(here/f) == sha(root/'source'/f)
    def set_state(stage):
        print(time.ctime(),a,stage,flush=True)
        tmp = folder/'state.tmp'
        tmp.write_text(json.dumps(dict(stage=stage,arm=a)))
        tmp.replace(folder/'state.json')
    def execute(stage, *args):
        set_state(stage)
        with (d/(stage+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-B','-u',*map(str,args)],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        rows = {}
        for a in variants:
            d = folder/a
            preset=a.removeprefix('adaptive-')
            policy='adaptive' if a.startswith('adaptive-') else 'fixed'
            d.mkdir(exist_ok=True)
            if not (d/'COMPLETE').exists():
                assert not (d/'last.pt').exists()
                cmd=[here/'train_v3.py']
                if preset in ('six','no-tv'):
                    assert sha(Path('dft.py'))=='bedfc782d43bb7665a47fda9639cbdf1f700f7590b6555346580d1e42fb2c0a1'
                    cmd=[here/'refine.py','dft']
                execute('train',*cmd,'--version','v3.0','--arm','WA-Full','--loss',preset,
                        *(['--weighting',policy] if ladder else []),
                        '--domain','UIEB','--manifest-dir','manifests_v3','--output',d,'--epochs',150,
                        '--batch-size',4,'--grad-accum',2,'--seed',42,'--eval-every',10,'--amp','--cudagraph',
                        '--defer-test')
            c = read(d/'config.json')
            assert all(c[k]==v for k,v in cfg.items() if k not in ('efficiency','loss_config'))
            assert c['loss_preset']==preset and read(d/'summary.json')['test'] is None
            assert c.get('weighting','fixed')==policy
            rows[a] = read(d/'summary.json')['val']
        if ladder:
            rows.update({a:read(root/'loss_refine'/a/'summary.json')['val'] for a in ('trio','trio-lab')})
            rows['no-tv']=read(root/'no_tv/UIEB/WA-Full/summary.json')['val']
        decision = select(rows, read(base/'summary.json')['val'])
        decision['weights'] = {a:sha(folder/a/'best.pt') for a in variants}
        path = folder/'validation_choice.json'
        if path.exists():
            assert read(path)==decision
        else:
            path.write_text(json.dumps(decision,indent=2))
        print(decision,flush=True)
        for a in variants:
            d = folder/a
            if not (d/'eval/summary.json').exists():
                execute('eval',here/'eval_v3.py','--domain','UIEB','--checkpoint',d/'best.pt',
                        '--manifest','manifests_v3/UIEB/test.csv','--output',d/'eval','--save-images',89)
        execute('diagnostic',here/'measure.py')
        set_state('packing')
        if ladder:
            for name in variants:
                archive = folder/(name+'.tar')
                with tarfile.open(archive,'w') as tar:
                    tar.add(folder/name,arcname=name)
                info=dict(sha256=sha(archive),files={p.relative_to(folder/name).as_posix():sha(p)
                           for p in (folder/name).rglob('*') if p.is_file()})
                (folder/(name+'.verified.json')).write_text(json.dumps(info))
            (folder/'extra.json').write_text(json.dumps({k:sha(folder/k) for k in
                ('diagnostics.json','validation_choice.json')}))
            set_state('done')
            return
        archive = folder/'results.tar'
        with tarfile.open(archive,'w') as tar:
            for name in (*variants,'validation_choice.json','diagnostics.json'):
                tar.add(folder/name, arcname=name)
        info = dict(sha256=sha(archive), files={str(p.relative_to(folder)):sha(p)
                    for p in folder.rglob('*') if p.is_file() and (p.parent!=folder or
                    p.name in ('validation_choice.json','diagnostics.json'))})
        (folder/'archive.json').write_text(json.dumps(info,indent=2))
        set_state('done')
    except Exception:
        set_state('failed')
        raise

if __name__=='__main__':
    if sys.argv[1:2]==['dft']:
        import runpy, train_v3, losses_v3
        sys.argv.pop(1)
        runpy.run_path('dft.py',run_name='__main__')
    else:
        main()
