"""Validate all test rows and checkpoint selections, then create a portable archive."""
import csv
import hashlib
import math
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from common import HERE, WORK, TRAIN, REPORT, SPEC, read, save, sha, rows, tests
from nr_quality import KEYS

ZIP='CCM-Net-LAUD-fixed4.zip'
METRICS=['PSNR','SSIM','LPIPS','MSE_255','MSE_01','Score',*KEYS, *('input_'+k for k in KEYS)]


def table(name,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with (REPORT/name).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def compare(name,d,records,summary,intervals):
    c,w=(records[k] for k in ('CCM','WA'))
    assert [r['id'] for r in c]==[r['id'] for r in w]
    metrics=[m for m in METRICS if m in c[0]]
    arrays={}
    for key,data in records.items():
        assert all(set(r)=={'id',*metrics} for r in data)
        a=np.array([[r[m] for m in metrics] for r in data],dtype=np.float64)
        assert np.isfinite(a).all()
        arrays[key]=a
        summary.append(dict(test=name,source=d,model=key,n=len(data),**dict(zip(metrics,a.mean(0)))))
    diff=arrays['CCM']-arrays['WA']
    rng=np.random.default_rng(42)
    boot=np.concatenate([diff[rng.integers(0,len(c),(100,len(c)))].mean(1) for _ in range(100)])
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    for i,m in enumerate(metrics):
        if not m.startswith('input_'):
            intervals.append(dict(test=name,metric=m,CCM_minus_WA=diff[:,i].mean(),lower95=lo[i],upper95=hi[i]))


def package():
    from train_domain import choose
    import torch
    from model import CCMNet
    assert __debug__
    REPORT.mkdir(parents=True,exist_ok=True)
    summary,intervals,per,valid,logs=[],[],[],[],[]
    bundle={}
    results={}
    for d in TRAIN:
        root=WORK/d
        cfg=read(root/'config.json')
        ev=read(root/'evaluation.json')
        sel=read(root/'selection.json')
        vals=read(root/'val_history.json')
        hist=read(root/'train_history.json')
        epochs=SPEC[d]['epochs']
        assert cfg['protocol']==SPEC[d] and d==ev['domain']==cfg['domain']
        assert [r['epoch'] for r in vals]==sorted(set(range(10,epochs+1,10))|{epochs})
        assert [r['epoch'] for r in hist]==list(range(1,epochs+1))
        assert all(r['batch']==r['total']==SPEC[d]['counts']['train']//4 for r in hist)
        assert sel==choose(vals) and ev['epoch']==sel['epoch']
        assert ev['weights']['WA']==SPEC[d]['sha256'] and ev['wa_epoch']==SPEC[d]['epoch']
        pt=root/('epoch_%04d.pt'%sel['epoch'])
        assert sha(pt)==ev['weights']['CCM']==sel['sha256']
        ck=torch.load(pt,weights_only=True,map_location='cpu')
        assert ck['domain']==d and ck['epoch']==sel['epoch'] and ck['val']==sel['val']
        CCMNet().load_state_dict(ck['weights'],strict=True)
        bundle[f'weights/{d}.pt']=pt
        logs.extend(hist)
        valid.extend(dict(domain=d,epoch=r['epoch'],selected=r==sel,**r['val'],sha256=r['sha256']) for r in vals)
        results[d]=dict(config=cfg,selection=sel,evaluation=ev)
        assert set(ev['results'])==set(tests(d))
        for name in tests(d):
            sub=root/'eval'/name
            s=ev['results'][name]
            ids=[r['id'] for r in rows(name,'test')]
            assert s==read(sub/'summary.json') and s['n']==len(ids)
            assert s['manifest_sha256']==SPEC[name]['splits']['test']
            assert all((sub/'images'/(i+'.png')).stat().st_size>0 for i in ids)
            data={k:read(sub/(k+'.json')) for k in ('CCM','WA')}
            for key,records in data.items():
                assert [r['id'] for r in records]==ids
                assert set(s[key])==set(records[0])-{'id'}
                needed={'PSNR','SSIM','LPIPS','Score','MSE_01','MSE_255'} if name in TRAIN else set(KEYS)|{'input_'+k for k in KEYS}
                if name.startswith('EUVP-'):
                    needed.update(['UIQM','UCIQE'])
                assert needed<=set(s[key])<=set(METRICS)
                for m,v in s[key].items():
                    assert math.isclose(v,float(np.mean([r[m] for r in records])),abs_tol=1e-10)
                per.extend(dict(test=name,model=key,**r) for r in records)
            compare(name,d,data,summary,intervals)
            if name=='EUVP-d':
                audit=read(WORK/'cache'/d/(name+'_test.json'))
                assert [r['id'] for r in audit]==ids
                indices={}
                for i,r in enumerate(audit):
                    indices.setdefault((r['input'],r['target']),i)
                unique={k:[records[i] for i in indices.values()] for k,records in data.items()}
                compare(name+'-unique',d,unique,summary,intervals)
    assert len(per)==2836 and len(summary)==16 and len(logs)==375
    for filename,records in [('summary.csv',summary),('per_image.csv',per),('validation.csv',valid),
                             ('train.csv',logs),('paired_bootstrap.csv',intervals)]:
        table(filename,records)
        bundle[filename]=REPORT/filename
    save(REPORT/'results.json',results)
    bundle['results.json']=REPORT/'results.json'
    lines=['# CCM-Net under the LAUD-UIE independent training protocol','',
           'Four fresh runs. LSUI is excluded. WA denotes WaveAxial-UIE, evaluated on the same machine.',
           'The archive contains the validation-selected CCM-Net weights, training and validation histories,',
           'per-image scores, paired confidence intervals, configuration and checkpoint digests.',
           'See experiments/ccmnet/fixed4/README.md in the repository for the protocol and loading instructions.','',
           '| Source | Selected epoch | Validation PSNR | Validation SSIM | Validation LPIPS |',
           '|---|---:|---:|---:|---:|']
    for d,r in results.items():
        s=r['selection']
        lines.append('| {} | {} | {PSNR:.4f} | {SSIM:.5f} | {LPIPS:.5f} |'.format(d,s['epoch'],**s['val']))
    lines+=['','| Test | Model | N | PSNR (dB) | SSIM | LPIPS | UIQM ↑ | UCIQE ↑ | NIQE ↓ | MUSIQ ↑ | Entropy ↑ |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        cells=[r['test'],r['model'],str(r['n'])]+[f'{r[k]:.5f}' if k in r else '—'
                for k in ('PSNR','SSIM','LPIPS',*KEYS)]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','EUVP-d-unique is a sensitivity check after removing repeated input/target SHA-256 pairs.',
            'The primary EUVP-d test uses all manifest entries. The no-reference tests use frozen weights.',
            'Intervals describe image sampling for this single seed. They do not measure run-to-run variance.','']
    (REPORT/'README.md').write_text('\n'.join(lines),encoding='utf8',newline='\n')
    bundle['README.md']=REPORT/'README.md'
    checks={name:sha(p) for name,p in bundle.items()}
    tmp=REPORT/(ZIP+'.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in bundle.items():
            z.write(p,name)
        z.writestr('SHA256SUMS',''.join(f'{h}  {name}\n' for name,h in checks.items()))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in checks.items())
    tmp.replace(REPORT/ZIP)
    (REPORT/'SHA256SUMS').write_text(sha(REPORT/ZIP)+'  '+ZIP+'\n',encoding='ascii',newline='\n')
    print('Verified',len(per),'per-model image rows and',len(TRAIN),'checkpoints.',sha(REPORT/ZIP))


if __name__=='__main__':
    if not __debug__:
        sys.exit('Verification requires Python without -O')
    package()
