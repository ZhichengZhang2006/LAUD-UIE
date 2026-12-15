"""Inspect the regularized field directly, both at the selected checkpoint and epoch 60."""
from run import env,base,read,sha
from refine import folder,variants
import os,sys,json
os.environ.update(env)
sys.path.insert(0,env['PYTHONPATH'])
import torch
from model_v3 import build_v3_model, total_variation, haar_dwt
from data_v3 import ManifestDataset256
from metrics_v3 import EvaluatorV3
from pathlib import Path

@torch.inference_mode()
def main():
    data=ManifestDataset256(Path('manifests_v3/UIEB/test.csv'))
    samples=[(r['id'],r['input'][None].cuda(),r['target'][None].cuda()) for r in data]
    assert len(samples)==89
    ev=EvaluatorV3('cuda')
    results={}
    for a,d in [('original',base),*((k,folder/k) for k in variants)]:
        chosen=read(d/'summary.json')['selected_epoch']
        results[a]={}
        for epoch in sorted({chosen,60}):
            path=d/'candidates'/f'epoch_{epoch:04d}.pt'
            ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['epoch']==epoch
            net=build_v3_model(ck['model_config']).cuda().eval()
            net.load_state_dict(ck['weights'],strict=True)
            fields=[]
            handle=net.head.field.register_forward_hook(lambda m,x,y:fields.append(y))
            rows=[]
            for name,x,y in samples:
                out=net(x,aux=True)
                z=fields.pop()
                assert z.shape==(1,12,32,32) and not fields
                raw=out['raw'];pred=out['image']
                sc=ev.score_batch(pred,y)
                # Match paper/v30/bands.py even under finite-precision convolutions.
                err=(haar_dwt(pred)[1]-haar_dwt(y)[1]).abs().mean()
                rows.append(dict(id=name,tv=total_variation(z).item(),outside_pct=100*((raw<0)|(raw>1)).float().mean().item(),
                                 overshoot=(raw-pred).abs().mean().item(),detail=err.item(),**{k:v[0] for k,v in sc.items()}))
            handle.remove()
            results[a][epoch]={'checkpoint_sha256':sha(path),'rows':rows}
            print(a,epoch,len(rows),flush=True)
    path=folder/'diagnostics.json'
    path.write_text(json.dumps(results,allow_nan=False))
    print(sha(path))
if __name__=='__main__':main()
