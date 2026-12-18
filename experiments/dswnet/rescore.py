"""Repeat DSW-Net and fixed4 inference from the repository root, without training."""
import argparse
import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'laud_v3'), str(ROOT/'tmp/dsw_five')]
from data_v3 import sha256, ManifestDataset256
from metrics_v3 import EvaluatorV3, composite_score
from model_v3 import build_v3_model
from nr_quality import NRQuality, KEYS, FILES
from eval_nr_v3 import score_nr_rgb
from sfw import SFWnet

NR = {'C60':'UIEB', 'U45':'UIEB', 'EUVP':'EUVP-s'}
REPORT = ROOT/'reports/dswnet_fixed5_20261215'
OUT = ROOT/'runs_v3/dswnet_rescore_20261218'
WA = json.loads((ROOT/'weights/fixed4/protocol.json').read_bytes())
DSW = json.loads((REPORT/'weights.json').read_bytes())['weights']


def load(src,key):
    path = ROOT/'weights'/('dswnet' if key=='DSW' else 'fixed4')/(src+'.pt')
    cfg = (DSW if key=='DSW' else WA)[src]
    if sha256(path)!=cfg['sha256']:
        raise ValueError(path)
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert state['domain']==src and state['epoch']==cfg['epoch']
    net = SFWnet() if key=='DSW' else build_v3_model(state['model_config'])
    net.load_state_dict(state['weights'],strict=True)
    return net.cuda().eval().requires_grad_(False)


def save(path,data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)


def evaluate(d,metric,out):
    src = NR.get(d,d)
    path = ROOT/'manifests_v3'/d/'test.csv'
    spec = json.loads((REPORT/'a100/results.json').read_bytes())['runs'][src]['protocol'][d]
    assert sha256(path)==(spec['manifest_sha256'] if d in NR else spec['manifest_sha256']['test'])
    hashes = {s[66:]:s[:64] for s in (ROOT/'manifests_v3/hashes'/(d+'.sha256')).read_text().splitlines()}
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(set(r['id'] for r in rows))==(spec['n'] if d in NR else spec['counts']['test'])
    if d not in NR:
        pairs = ManifestDataset256(path,allow_scaled_pair=d=='UFO-120',cache_in_ram=False)
    models = {key:load(src,key) for key in ('DSW','WA')}
    for key in models:
        (out/key/d/'images').mkdir(parents=True,exist_ok=True)
    results = []
    for i,r in enumerate(rows):
        name = r['id']
        assert Path(name).name==name
        for k in ('input','target'):
            if r.get(k):
                assert sha256(path.parent/r[k])==hashes[r[k].removeprefix('../../')]
        entry = dict(id=name)
        if d in NR:
            with Image.open(path.parent/r['input']) as im:
                arr = np.array(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            x = torch.from_numpy(arr.transpose(2,0,1).copy()).float().div_(255)[None].cuda()
            entry['input'] = metric(x,score_nr_rgb)
        else:
            pair = pairs[i]
            assert pair['id']==name
            x,y = pair['input'][None].cuda(),pair['target'][None].cuda()
        for key,model in models.items():
            pred = model(x).float()
            assert pred.shape==x.shape and torch.isfinite(pred).all()
            pred = pred.clamp(0,1)
            if d in NR:
                scores = metric(pred,score_nr_rgb)
            else:
                scores = {k:float(v[0]) for k,v in metric.score_batch(pred,y).items()}
                scores['Score'] = composite_score(scores)
            entry[key] = scores
            rgb = pred[0].permute(1,2,0).cpu().numpy()
            Image.fromarray((rgb*255).round().astype(np.uint8)).save(out/key/d/'images'/(name+'.png'),compress_level=1)
        results.append(entry)
        if (i+1)%50==0:
            print(d,i+1,len(rows),flush=True)
    meta = dict(dataset=d,source=src,manifest_sha256=sha256(path),n=len(rows),
                weights=dict(DSW=DSW[src]['sha256'],WA=WA[src]['sha256']),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                precision='FP32',batch=1,size=256,transform='torch.fft',records=results)
    if d in NR:
        meta.update(pyiqa=version('pyiqa'),iq_files=FILES,metrics=KEYS)
    save(out/(d+'.json'),meta)
    print('complete',d,results[0],flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only',choices=['nr','fr','all'],default='all')
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    if args.only!='fr':
        metric = NRQuality()
        for d in NR:
            evaluate(d,metric,args.output)
        del metric
    if args.only!='nr':
        metric = EvaluatorV3()
        for d in DSW:
            evaluate(d,metric,args.output)


if __name__=='__main__':
    main()
