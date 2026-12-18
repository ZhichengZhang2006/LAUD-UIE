"""Score frozen validation-selected CCM-Net and the matching WA-Full checkpoint."""
import sys
import gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from common import WORK, SPEC, TRAIN, read, save, sha, manifest, tests
from prepare import verify
from train_domain import choose
from model import CCMNet
from model_v3 import build_v3_model
from metrics_v3 import EvaluatorV3, profile_efficiency, composite_score
from torch.utils.data import DataLoader
from data_v3 import ManifestDataset256
import torch
import numpy as np
from PIL import Image
from underwater_metrics_v3 import score_underwater
from nr_quality import NRQuality, FILES


def underwater(rgb,entropy):
    result=score_underwater(rgb)
    if entropy:
        r,g,b=rgb.astype(np.float64).transpose(2,0,1)
        gray=np.round((.299*r+.587*g+.114*b)*255.).clip(0,255).astype(np.uint8)
        hist=np.bincount(gray.ravel(),minlength=256)
        p=hist[hist>0]/hist.sum()
        result['Entropy']=float(-np.sum(p*np.log2(p)))
    return result


def inputs(d):
    if d in TRAIN:
        ds=ManifestDataset256(manifest(d),cache_in_ram=False,allow_scaled_pair=d=='UFO-120')
        for batch in DataLoader(ds,batch_size=1):
            yield batch['id'][0],batch['input'],batch['target']
    else:
        from common import rows
        for r in rows(d,'test'):
            with Image.open(manifest(d).parent/r['input']) as im:
                a=np.array(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            yield r['id'],torch.from_numpy(a.transpose(2,0,1).copy()).float().div_(255.)[None],None


def control(d):
    path=Path('weights/fixed4')/(d+'.pt')
    assert sha(path)==SPEC[d]['sha256']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['epoch']==SPEC[d]['epoch'] and state['domain']==d
    model=build_v3_model(state['model_config'])
    model.load_state_dict(state['weights'],strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(d):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    root=WORK/d
    best=read(root/'selection.json')
    assert best==choose(read(root/'val_history.json'))
    ckpt=root/('epoch_%04d.pt'%best['epoch'])
    assert sha(ckpt)==best['sha256']
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert state['domain']==d and state['epoch']==best['epoch'] and state['val']==best['val']
    ccm=CCMNet()
    ccm.load_state_dict(state['weights'],strict=True)
    models={'CCM':ccm.eval().requires_grad_(False),'WA':control(d)}
    report=dict(domain=d,epoch=best['epoch'],wa_epoch=SPEC[d]['epoch'],weights=dict(CCM=sha(ckpt),WA=SPEC[d]['sha256']),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='FP32',
                batch_size=1,size=256,efficiency={},results={})
    for k,net in models.items():
        report['efficiency'][k]=profile_efficiency(net.cuda(),'cuda',256)
        net.cpu()
        gc.collect()
        torch.cuda.empty_cache()
    evaluator=EvaluatorV3()
    for net in models.values():
        net.cuda()
    quality = None
    for name in tests(d):
        if name not in TRAIN and quality is None:
            quality = NRQuality()
            report['nr_metric_files'] = FILES
        with ThreadPoolExecutor(4) as pool:
            audit=verify(name,'test',pool)
        assert audit==read(WORK/'cache'/d/(name+'_test.json'))
        sub=root/'eval'/name
        (sub/'images').mkdir(exist_ok=True,parents=True)
        scores={k:[] for k in models}
        extra=name not in TRAIN or name.startswith('EUVP-')
        for ix,(id_,x,y) in enumerate(inputs(name)):
            assert id_==audit[ix]['id'] and Path(id_).name==id_
            x=x.cuda()
            if y is None:
                source = quality(x, lambda rgb: underwater(rgb, True))
            elif extra:
                source = underwater(x[0].permute(1,2,0).cpu().numpy(),False)
            if y is not None:
                y=y.cuda()
            for k,net in models.items():
                p=net(x).float().clamp(0.,1.)
                assert p.shape==(1,3,256,256) and torch.isfinite(p).all()
                row=dict(id=id_)
                if y is not None:
                    row.update({m:float(v[0]) for m,v in evaluator.score_batch(p,y).items()})
                    row['Score']=composite_score(row)
                rgb=p[0].permute(1,2,0).cpu().numpy()
                if extra:
                    row.update(quality(p, lambda a: underwater(a, True)) if y is None else underwater(rgb,False))
                    row.update({'input_'+m:v for m,v in source.items()})
                if k=='CCM':
                    Image.fromarray((rgb*255).round().astype(np.uint8)).save(sub/'images'/(id_+'.png'),compress_level=1)
                scores[k].append(row)
        summary=dict(n=len(audit),manifest_sha256=sha(manifest(name)))
        for k,records in scores.items():
            assert len(records)==len(audit)
            save(sub/(k+'.json'),records)
            summary[k]={m:float(np.mean([r[m] for r in records])) for m in records[0] if m!='id'}
        save(sub/'summary.json',summary)
        report['results'][name]=summary
        print(name,summary)
    save(root/'evaluation.json',report)


if __name__=='__main__':
    assert sys.argv[1] in TRAIN
    evaluate(sys.argv[1])
