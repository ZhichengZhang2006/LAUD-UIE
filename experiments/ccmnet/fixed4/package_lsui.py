"""Verify and export the LSUI extension without modifying the original four-domain archive."""
import csv
import hashlib
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import REPORT, SPEC, WORK, read, rows, save, sha
from package import compare, table
from paired_report import FR, LABELS, NOTE, cells, grid
from train_domain import choose
from model import CCMNet
import torch

D = 'LSUI'
ARCHIVE = 'CCM-Net-LSUI.zip'
PAST = Path('reports/ccmnet_fixed4_20261217/paired_comparison.csv')
DOMAINS = ['UIEB', 'UFO-120', 'EUVP-s', 'EUVP-d', D]


def combine(extra):
    with PAST.open(encoding='utf-8-sig') as f:
        scored = [r for r in csv.DictReader(f) if r['test'] in DOMAINS[:-1]]
    scored.extend(extra)
    labels = [r['model'] for r in extra]
    assert len(scored)==15 and len(set(labels))==3
    for tag in labels:
        part = [r for r in scored if r['model']==tag]
        assert [r['test'] for r in part]==DOMAINS
        assert [int(r['n']) for r in part]==[89,120,219,555,428]
        for mode in ('macro','image_weighted'):
            w = [1 if mode=='macro' else int(r['n']) for r in part]
            means = {k:math.fsum(float(r[k])*a for r,a in zip(part,w))/sum(w) for k in FR}
            scored.append(dict(test=mode,n=1411,model=tag,epoch='',**means))
    return scored


def package():
    assert __debug__ and set(SPEC)=={D} and REPORT.name=='ccmnet_lsui_20261218'
    root = WORK/D
    sub = root/'eval'/D
    sel = read(root/'selection.json')
    vals = read(root/'val_history.json')
    hist = read(root/'train_history.json')
    cfg = read(root/'config.json')
    ev = read(root/'evaluation.json')
    assert cfg['protocol']==SPEC[D] and cfg['domain']==ev['domain']==D
    assert [r['epoch'] for r in hist]==list(range(1,61))
    assert all(r['batch']==r['total']==847 and math.isfinite(r['loss']) for r in hist)
    assert [r['epoch'] for r in vals]==list(range(10,61,10))
    assert sel==choose(vals) and ev['epoch']==sel['epoch']
    pt = root/('epoch_%04d.pt'%sel['epoch'])
    assert sha(pt)==sel['sha256']==ev['weights']['CCM']
    assert ev['weights']['WA']==SPEC[D]['sha256'] and ev['wa_epoch']==SPEC[D]['epoch']
    ck = torch.load(pt,map_location='cpu',weights_only=True)
    assert ck['domain']==D and ck['val']==sel['val'] and ck['epoch']==sel['epoch']
    CCMNet().load_state_dict(ck['weights'],strict=True)
    ids = [r['id'] for r in rows(D,'test')]
    s = ev['results'][D]
    assert s==read(sub/'summary.json') and s['n']==len(ids)==428
    assert s['manifest_sha256']==SPEC[D]['splits']['test']
    assert all((sub/'images'/(i+'.png')).stat().st_size>0 for i in ids)
    records = {tag:read(sub/(tag+'.json')) for tag in ('CCM','WA')}
    per, summary, ci = [], [], []
    for tag,rr in records.items():
        assert [r['id'] for r in rr]==ids
        assert set(FR)<=set(s[tag])
        for k,v in s[tag].items():
            assert math.isclose(v,math.fsum(r[k] for r in rr)/len(rr),abs_tol=1e-10)
        assert all(math.isclose(r['MSE_255'],r['MSE_01']*65025,rel_tol=2e-6,abs_tol=1e-8) for r in rr)
        per.extend(dict(model=tag,**r) for r in rr)
    compare(D,D,records,summary,ci)
    g = read(Path('weights/g5_bahvi_full/protocol.json'))['domains'][D]
    assert g['splits']==SPEC[D]['splits']
    assert sha('weights/g5_bahvi_full/LSUI.pt')==g['sha256']
    extra = []
    for label,epoch,scores in [('G5 (A100)',g['selected_epoch'],g['test_metrics']),
                               ('CCM-Net',sel['epoch'],s['CCM']), ('WA (fixed4)',ev['wa_epoch'],s['WA'])]:
        extra.append(dict(test=D,n=428,model=label,epoch=epoch,**{k:scores[k] for k in FR}))
    combined = combine(extra)
    REPORT.mkdir(parents=True,exist_ok=True)
    table('summary.csv',extra)
    table('five_domain_comparison.csv',combined)
    table('per_image.csv',per)
    table('paired_bootstrap.csv',ci)
    table('train.csv',hist)
    table('validation.csv',[dict(epoch=r['epoch'],selected=r==sel,**r['val'],sha256=r['sha256']) for r in vals])
    save(REPORT/'results.json',dict(config=cfg,selection=sel,evaluation=ev,G5_archive=g,
                                     prior_comparison_sha256=sha(PAST)))
    lines = ['# CCM-Net · LSUI and five-domain results','',
             'LSUI was trained independently from scratch with 3,390 training, 425 validation and 428 test pairs.',
             'The final EMA was selected from epochs 40, 50 and 60 by validation only.',
             'G5 uses the archived A100 results. CCM-Net and historical WA (fixed4) use the local RTX 4060 Laptop GPU.',
             'The 95% paired intervals compare CCM-Net minus WA, with 10,000 image resamples, seed 42.',
             NOTE, '', 'Macro weights the five domains equally. Image-weighted scores use all 1,411 test pairs.',
             'The original four-domain archive and three no-reference sets are unchanged.', '']
    lines += grid(['Test','Images','Model','Epoch',*LABELS],
                  [[r['test'],r['n'],r['model'],r['epoch'] or '—',*cells(r)] for r in combined])
    (REPORT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    files = {p:REPORT/p for p in ['README.md','results.json','summary.csv','five_domain_comparison.csv',
             'per_image.csv','paired_bootstrap.csv','train.csv','validation.csv']}
    files['weights/LSUI.pt'] = pt
    tmp = REPORT/(ARCHIVE+'.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for k,p in files.items():
            z.write(p,k)
        z.writestr('SHA256SUMS',''.join(f'{sha(p)}  {k}\n' for k,p in files.items()))
    with ZipFile(tmp) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==sha(p) for k,p in files.items())
    tmp.replace(REPORT/ARCHIVE)
    digest = sha(REPORT/ARCHIVE)
    (REPORT/'SHA256SUMS').write_text(digest+'  '+ARCHIVE+'\n',encoding='ascii',newline='\n')
    save(WORK/'packaged.json',dict(sha256=digest,epoch=sel['epoch'],n=428))
    print('Verified',digest)
