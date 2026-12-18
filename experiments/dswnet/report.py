"""Audit and summarize the eight saved evaluations. Requires NumPy, no GPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'reports/dswnet_fixed5_20261215'
FR = ['PSNR','SSIM','LPIPS','MSE_255']
NR = ['UIQM','UCIQE','NIQE','MUSIQ','Entropy']
LOW = {'MSE_255','NIQE','LPIPS'}
TRANSFER = {'C60':'UIEB','U45':'UIEB','EUVP':'EUVP-s'}


def read(p):
    return json.loads(p.read_bytes())


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def interval(d,metric,a,b,rng):
    diff = np.subtract(a,b)
    n = len(diff)
    samples = np.concatenate([diff[rng.integers(n,size=(500,n))].mean(1) for _ in range(20)])
    lo,hi = np.quantile(samples,[.025,.975])
    return dict(dataset=d,metric=metric,n=n,DSW=float(np.mean(a)),WA=float(np.mean(b)),
                DSW_minus_WA=float(diff.mean()),lo=float(lo),hi=float(hi),
                dsw_wins=int(np.sum(diff<0 if metric in LOW else diff>0)),ties=int(np.sum(diff==0)))


def audit(d,src,meta,records,weights):
    path = ROOT/'manifests_v3'/d/'test.csv'
    manifest = rows(path)
    assert meta['source']==src and meta['dataset']==d
    assert meta['manifest_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta['weights']=={m:spec[src]['sha256'] for m,spec in weights.items()}
    assert meta['precision']=='FP32' and meta['size']==256 and meta['batch']==1
    assert len(records)==meta['n']==len({r['id'] for r in records})
    assert [x['id'] for x in manifest]==[x['id'] for x in records]
    for row in records:
        for key in (['DSW','WA','input'] if d in TRANSFER else ['DSW','WA']):
            v = row[key]
            assert all(map(math.isfinite,v.values()))
            if d in TRANSFER:
                assert list(v)==NR and meta['pyiqa']=='0.1.17'
            else:
                assert set(v)==set(FR+['MSE_01','Score'])
                assert math.isclose(v['MSE_01']*65025,v['MSE_255'],rel_tol=2e-6)
                assert abs(v['PSNR']+10*math.log10(max(1e-12,v['MSE_01'])))<1e-5
                assert abs(v['Score']-(v['PSNR']+40*v['SSIM']-15*v['LPIPS']))<1e-5
    return manifest


def dedup(manifest,records):
    hashes = {s[66:]:s[:64] for s in (ROOT/'manifests_v3/hashes/EUVP-d.sha256').read_text().splitlines()}
    unique = {}
    for entry,score in zip(manifest,records,strict=True):
        key = tuple(hashes[entry[k].removeprefix('../../')] for k in ('input','target'))
        unique.setdefault(key,score)
    assert len(unique)==554
    return list(unique.values())


def table(summary,metrics):
    lines = ['| 测试集 | 权重域 | 模型 | 轮次 | 张数 | '+' | '.join(k+(' ↓' if k in LOW else ' ↑') for k in metrics)+' |',
             '|---|---|---|---:|---:|'+'---:|'*len(metrics)]
    for row in summary:
        if metrics[0] in row and not row['dataset'].endswith('_dedup'):
            keys = ['dataset','source','model','epoch','n']
            vals = [str(row[k]) for k in keys]+[f'{row[k]:.5f}' for k in metrics]
            lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scores',type=Path,default=R/'scores')
    args = p.parse_args()
    out = R if args.scores.resolve()==(R/'scores').resolve() else args.scores
    weights = {'DSW':read(R/'weights.json')['weights'],'WA':read(ROOT/'weights/fixed4/protocol.json')}
    old = {(x['dataset'],x['model']):x for x in rows(R/'a100/summary.csv')}
    summary,flat,checks,intervals,nr,meta,gallery = [],[],[],[],[],{},{}
    rng = np.random.default_rng(42)
    for d in [*weights['DSW'],*TRANSFER]:
        src = TRANSFER.get(d,d)
        obj = read(args.scores/(d+'.json'))
        rec = obj.pop('records')
        manifest = audit(d,src,obj,rec,weights)
        best = read(R/'training'/src/'selection.json')['best']
        assert all(best[k]==v for k,v in weights['DSW'][src].items())
        meta[d],gallery[d] = obj,rec
        metrics = NR if d in TRANSFER else FR
        for r in rec:
            flat.append(dict(dataset=d,id=r['id'],**{m+'_'+k:v for m in ('DSW','WA','input')
                                                     for k,v in r.get(m,{}).items()}))
        for m in (['DSW','WA','input'] if d in TRANSFER else ['DSW','WA']):
            row = dict(dataset=d,source=src,epoch=weights[m][src]['epoch'] if m in weights else '',
                       model=m,n=len(rec))
            for k in rec[0][m]:
                row[k] = math.fsum(r[m][k] for r in rec)/len(rec)
            if d in TRANSFER:
                nr.append(row)
            if m=='input':
                continue
            summary.append(row)
            before = old[d,m]
            assert int(before['n'])==len(rec) and int(before['epoch'])==row['epoch']
            for k in metrics:
                if before.get(k):
                    x = float(before[k])
                    checks.append(dict(dataset=d,model=m,n=len(rec),metric=k,A100=x,
                                       native=row[k],native_minus_A100=row[k]-x))
            if d=='EUVP-d':
                sample = dedup(manifest,rec)
                summary.append(dict(row,dataset=d+'_dedup',n=len(sample),
                                    **{k:math.fsum(r[m][k] for r in sample)/len(sample) for k in sample[0][m]}))
        for k in metrics:
            intervals.append(interval(d,k,[r['DSW'][k] for r in rec],[r['WA'][k] for r in rec],rng))
    assert len(flat)==1846 and len(intervals)==35 and sum(len(gallery[k]) for k in TRANSFER)==435
    write(out/'summary.csv',summary)
    write(out/'nr.csv',nr)
    write(out/'per_image.csv',flat)
    write(out/'bootstrap.csv',intervals)
    write(out/'checks.csv',checks)
    data = dict(runs=meta,summary=summary,nr=nr,intervals=intervals,checks=checks,
                bootstrap=dict(seed=42,resamples=10000,confidence=.95))
    (out/'results.json').write_bytes(json.dumps(data,indent=2,allow_nan=False).encode())
    payload = json.dumps(dict(data,gallery=gallery),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    (out/'index.html').write_bytes(html.replace('/*DATA*/',payload).encode())
    if out==R:
        doc = Path(__file__).with_name('results.md').read_text(encoding='utf8')
        (R/'README.md').write_bytes(doc.replace('<!--FR-->',table(summary,FR)).replace('<!--NR-->',table(nr,NR)).encode())
    print('Verified',len(flat),'images,',len(intervals),'paired intervals')


if __name__=='__main__':
    main()
