"""Recompute and audit the fixed/adaptive UIEB loss ladder from project-root files."""
from pathlib import Path
import csv, hashlib, json, math, os, sys, zipfile

import numpy as np

os.environ["UIEB_LOSS_LADDER"]="1"
from refine import folder,variants,select
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'laud_v3'))
from adaptive_v3 import relative_weights, TERMS

root=folder.parent
out=Path('reports/ablation_v30/loss_ladder')
order=['original','no-tv','six','five','trio-lab','trio','pair','pixel']
paths={'original':root/'UIEB/WA-Full','no-tv':root/'no_tv/UIEB/WA-Full',
       'trio':root/'loss_refine/trio','trio-lab':root/'loss_refine/trio-lab',
       **{k:folder/k for k in variants}}
names=['PSNR','SSIM','LPIPS']
fmt=[4,5,5]
removed=['tv','range','fft','mse','lab','lpips','ssim']
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def score(v):
    return v['PSNR']+40*v['SSIM']-15*v['LPIPS']
def csvfile(name,rows):
    with (out/name).open("w",encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)

def main():
    out.mkdir(parents=True,exist_ok=True)
    cfg0=read(paths['original']/'config.json')
    ids=[r['id'] for r in read(paths['original']/'eval/per_image.json')]
    assert len(set(ids))==89
    diag=read(folder/'diagnostics.json')
    diag.update({k:v for k,v in read(root/'loss_refine/diagnostics.json').items() if k in ('trio','trio-lab')})
    diag['no-tv']={}
    for key in ['selected','epoch60']:
        r=read(root/'no_tv/diagnostics'/(key+'.json'))['WA-Full']
        diag['no-tv'][str(r['epoch'])]=dict(checkpoint_sha256=r['sha256'],rows=r['rows'])
    choice=read(folder/'validation_choice.json')
    eligible=select({a:read(paths[a]/'summary.json')['val'] for a in [*variants,'trio','trio-lab','no-tv']},
                    read(paths['original']/'summary.json')['val'])
    assert all(choice[k]==v for k,v in eligible.items())
    output={'selection':choice,'results':{},'pairs':{}}
    wt=[['配置','损失项数','轮次',*TERMS,'总损失','根据记录重算损失']]
    summary=[['项数','权重方式','配置','选中轮','验证PSNR','验证SSIM','验证LPIPS','验证综合分','通过筛查',
              '测试PSNR','测试SSIM','测试LPIPS','测试综合分','高频MAE','同轮60 PSNR','同轮60 SSIM','同轮60 LPIPS','同轮60 综合分','权重相对路径']]
    arrays={'selected':{},'epoch60':{}}
    def convert(rows):
        assert [r['id'] for r in rows]==ids
        x=np.array([[r[k] for k in names] for r in rows])
        assert np.isfinite(x).all()
        return x
    for preset in order:
        count=8-order.index(preset)
        for a in [preset,'adaptive-'+preset]:
            if a not in paths:continue
            d=paths[a]
            adaptive=a!=preset
            c=read(d/'config.json')
            assert all(c[k]==v for k,v in cfg0.items() if k not in ('loss_config','efficiency'))
            expected=cfg0['loss_config'].copy()
            for k in removed[:8-count]:
                expected[k+'_weight']=0.
            if preset!='original':
                expected['charb_on_raw']=False
            assert c['loss_config']==expected
            assert c.get('weighting','fixed')==('adaptive' if adaptive else 'fixed')
            hist=read(d/'train_history.json')
            assert [r['epoch'] for r in hist]==list(range(1,151))
            assert all(math.isfinite(r['loss']) for r in hist)
            if adaptive:
                for i,row in enumerate(hist):
                    scale=max(0.,min(1.,(i+1-19)/20))
                    w=relative_weights(expected,hist[:i],scale)
                    assert len(w)==count and set(row['weights'])==set(w)
                    for k in w:
                        assert abs(row['weights'][k]-w[k])<1e-9
                    est=sum(row[k]*v for k,v in w.items())
                    assert abs(est-row['loss'])<1e-5
                    wt.append([a,count,i+1,*[w.get(k,0) for k in TERMS],row['loss'],est])
                assert hist[0]['weights']['charb']!=hist[-1]['weights']['charb']
            val=read(d/'val_history.json')
            assert [r['epoch'] for r in val]==list(range(10,151,10))
            peak=max(r['val']['PSNR'] for r in val[3:])
            best=max((r for r in val[3:] if r['val']['PSNR']>=peak-.15),
                     key=lambda r:(score(r['val']),r['val']['PSNR'],-r['epoch']))
            ep=best['epoch']
            ev=read(d/'eval/summary.json')
            assert ev['n']==89 and ev['manifest_sha256']==cfg0['manifest_sha256']['test']
            assert ev['selected_epoch']==ep==read(d/'summary.json')['selected_epoch']
            assert digest(d/'best.pt')==digest(d/best['path'])==ev['checkpoint_sha256']
            if a in variants:
                assert len(list((d/'eval/images').glob('*.png')))==89
                assert ev['checkpoint_sha256']==choice['weights'][a]
                assert read(d/'summary.json')['test'] is None
                for f in d.rglob('*.pt'):
                    with zipfile.ZipFile(f) as z:
                        assert z.testzip() is None
            record=dict(count=count,epoch=ep,validation=best['val'],eligible=a in choice['qualified'])
            for mode,j in [('selected',ep),('epoch60',60)]:
                chunk=diag[a][str(j)]
                assert digest(d/'candidates'/f'epoch_{j:04d}.pt')==chunk['checkpoint_sha256']
                x=convert(chunk['rows'])
                if mode=='selected':
                    test=convert(read(d/'eval/per_image.json'))
                    np.testing.assert_allclose(x,test,rtol=1e-5,atol=1e-5)
                    np.testing.assert_allclose(test.mean(0),[ev['metrics'][n] for n in names],atol=1e-9)
                    x=test
                arrays[mode][a]=x
                m=dict(zip(names,x.mean(0).tolist()))
                m['HF']=float(np.mean([r.get("detail",r.get("HF")) for r in chunk['rows']]))
                record[mode]=m
            output['results'][a]=record
            def vals(key):
                v=record[key]
                return [*[v[n] for n in names],score(v)]
            summary.append([count,'自适应' if adaptive else '固定',a,ep,*vals('validation'),
                            '基线' if count==8 else '是' if record['eligible'] else '否',
                            *vals('selected'),record['selected']['HF'],*vals('epoch60'),(d/'best.pt').as_posix()])
    csvfile('逐轮权重.csv',wt)
    csvfile('综合结果.csv',summary)
    bs=np.random.default_rng(42).integers(0,89,(20000,89))
    pairs=[['比较','评测','指标','均值差','95%下界','95%上界','改善张数','退步张数']]
    for a in paths:
        targets=['no-tv'] if a!='no-tv' else ['original']
        if a.startswith('adaptive-') and a!='adaptive-no-tv':
            targets.append(a.removeprefix('adaptive-'))
        for ref in targets:
            key=a+' vs '+ref
            entry=output['pairs'][key]={}
            for mode,mm in arrays.items():
                entry[mode]={}
                diff=mm[a]-mm[ref]
                dscore=diff@np.array([1,40,-15])
                for name,v in zip([*names,'score'],[*diff.T,dscore]):
                    lo,hi=np.quantile(v[bs].mean(1),[.025,.975]).tolist()
                    u=-v if name=='LPIPS' else v
                    pos,neg=int((u>0).sum()),int((u<0).sum())
                    entry[mode][name]=dict(mean=float(v.mean()),ci=[lo,hi],wins=pos,losses=neg)
                    pairs.append([key,mode,name,float(v.mean()),lo,hi,pos,neg])
    csvfile('配对差值.csv',pairs)
    (out/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('Validation leader',choice['leader'],'passed',choice['qualified'])
    for r in summary[1:]:
        print(r[2],r[3],*[round(x,6) for x in r[4:8]+r[9:13]+r[14:18]])
    for k,v in output['pairs'].items():
        if k.split(' vs ')[0].removeprefix('adaptive-')==k.split(' vs ')[1]:
            print(k,v['selected']['score'])

if __name__=='__main__':
    main()
