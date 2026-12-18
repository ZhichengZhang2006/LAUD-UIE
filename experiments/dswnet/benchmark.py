"""Evaluate one selected DSW-Net and its fixed-four control on the assigned tests."""
import csv
import gc
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import fourier
from audit import DOMAINS, FIXED, NR, manifest
from cache import SPEC, TRAIN, check
from data_v3 import sha256
from metrics_v3 import EvaluatorV3, profile_efficiency, composite_score
from model_v3 import build_v3_model
from nr_quality import NRQuality
from sfw import SFWnet
from suite import inputs, quality, save
from train import choose


def load_selected(d):
    root = Path('runs')/d
    meta = json.loads((root/'selection.json').read_bytes())
    assert meta['config'] == SPEC[d]
    epochs = SPEC[d]['epochs']
    assert [r['epoch'] for r in meta['history']] == [
        i for i in range(1,epochs+1) if i%10==0 or i==epochs]
    best = choose(meta['history'])
    assert best == meta['best']
    for k, digest in meta['hashes'].items():
        assert sha256(k) == digest, k
    path = root / ('epoch_%04d.pt' % best['epoch'])
    assert sha256(path) == best['sha256']
    ck = torch.load(path, map_location='cpu', weights_only=True)
    assert ck['epoch'] == best['epoch'] and ck['domain'] == d and ck['val'] == best['val']
    model = SFWnet()
    model.load_state_dict(ck['weights'], strict=True)
    with path.open('rb') as src, (OUT/'best.pt').open('wb') as dst:
        shutil.copyfileobj(src,dst)
    assert sha256(OUT/'best.pt') == best['sha256']
    return model.eval().requires_grad_(False), best


def control(d):
    epoch = SPEC[d]['wa_epoch']
    path = FIXED/'UIEB.pt' if d=='UIEB' else FIXED/'results'/d/'candidates'/f'epoch_{epoch:04d}.pt'
    if not path.is_file():
        path = FIXED/'weights/fixed4'/(d+'.pt')
    assert sha256(path) == SPEC[d]['wa_sha256']
    state = torch.load(path,map_location='cpu',weights_only=False)
    assert state['epoch']==epoch and state['domain']==d
    model = build_v3_model(state['model_config'])
    model.load_state_dict(state['weights'],strict=True)
    return model.cuda().eval().requires_grad_(False)


def evaluate(model, evaluator, d, key, digest, nr=None):
    sub = OUT/key/d
    (sub/'images').mkdir(exist_ok=True, parents=True)
    records = []
    for b in inputs(d):
        name = b['id'][0]
        assert name == Path(name).name
        pred = model(b['input'].cuda()).float().clamp(0.,1.)
        assert pred.shape == (1,3,256,256) and torch.isfinite(pred).all()
        row = dict(id=name)
        if d not in NR:
            scores = evaluator.score_batch(pred, b['target'].cuda())
            row.update({k: float(v[0]) for k,v in scores.items()})
            row['Score'] = composite_score(row)
        rgb = pred[0].permute(1,2,0).cpu().numpy()
        if d in NR:
            if nr is None:
                raise ValueError('Missing five-metric NR evaluator')
            source = nr(b['input'].cuda(), lambda x: quality(x, True))
            row.update(nr(pred, lambda x: quality(x, True)))
            row.update({'input_'+k:v for k,v in source.items()})
        records.append(row)
        Image.fromarray((rgb*255).round().astype(np.uint8)).save(sub/'images'/(name+'.png'), compress_level=1)
    assert len(records) == DOMAINS[d]
    summary = dict(dataset=d, model=key, n=len(records), checkpoint_sha256=digest,
                   manifest_sha256=sha256(manifest(d)),
                   metrics={k: float(np.mean([r[k] for r in records])) for k in records[0] if k!='id'})
    save(sub/'per_image.json', records)
    save(sub/'summary.json', summary)
    print(summary)
    return dict(dataset=d,model=key,n=len(records),**summary['metrics'])


@torch.inference_mode()
def main(domain):
    global OUT
    assert domain in TRAIN
    OUT = Path('results')/domain
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    domains = [domain]+[k for k in DOMAINS if SPEC[k].get('source')==domain]
    seen = {row[k] for split in ('train','val') for row in check(domain,split) for k in ('input','target')}
    for d in domains:
        audit = check(d,'test')
        assert all(row[k] not in seen for row in audit for k in ('input','target') if k in row)
        save(OUT/(d+'_audit.json'),audit)
    model,best = load_selected(domain)
    val = torch.from_numpy(np.load(Path('cache')/domain/'val.npy',mmap_mode='r')[:4,0].copy()).float()/255.
    native = model(val)
    fourier.install()
    diff = (native-model(val)).abs()
    fft = dict(mae=diff.mean().item(),max_abs=diff.max().item())
    print('FFT check',fft)
    assert fft['mae'] < .001
    model.cuda()
    efficiency = {'DSW': profile_efficiency(model,'cuda',256)}
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    wa = control(domain)
    efficiency['WA'] = profile_efficiency(wa,'cuda',256)
    weights = dict(DSW=best['sha256'],WA=SPEC[domain]['wa_sha256'])
    save(OUT/'run.json',dict(domain=domain,best=best,efficiency=efficiency,fft_check=fft,
         device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         precision='FP32',batch=1,size=256,protocol=SPEC,weights=weights,
         scripts={p.name:sha256(p) for p in Path('.').glob('*.py')}))
    evaluator = EvaluatorV3()
    models = {'DSW':model.cuda(),'WA':wa}
    nr = NRQuality() if any(d in NR for d in domains) else None
    table = [evaluate(net,evaluator,d,key,weights[key],nr) for d in domains for key,net in models.items()]
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)
    print('DONE')


if __name__ == '__main__':
    main(sys.argv[1])
