"""Evaluate individual interventions on the same frozen E60 weights with batch size one."""
from queue_train import ENV, archive
from prepare import *
import os, sys, importlib.util, statistics
os.environ.update(ENV)
sys.path.insert(0,ENV['PYTHONPATH'])
sys.path.insert(0,str(SRC.resolve()))
import torch
from data_v3 import ManifestDataset256
from metrics_v3 import EvaluatorV3
from model_v3 import build_v3_model
from train_v3 import resolve_version_preset

@torch.inference_mode()
def main():
    output=STUDY/'frozen'
    output.mkdir(exist_ok=True)
    plan=read(STUDY/'protocol.json')
    assert all(sha(SRC/f)==v for f,v in plan['internal_sha256'].items())
    path=BASE/'UIEB/WA-Full/best.pt'
    assert sha(path)==plan['reference_sha256']
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    assert ckpt['epoch']==60 and ckpt['arm']=='WA-Full'
    test=Path('manifests_v3/UIEB/test.csv')
    assert sha(test)==plan['manifest_sha256']['test']
    data=ManifestDataset256(test,augment=False)
    batches=[(item['id'],item['input'][None].cuda(),item['target'][None].cuda()) for item in data]
    assert len(batches)==89
    ev=EvaluatorV3('cuda')
    orig=importlib.util.spec_from_file_location('original_model',BASE/'source/model_v3.py')
    module=importlib.util.module_from_spec(orig)
    sys.modules[orig.name]=module
    orig.loader.exec_module(module)
    ref=module.build_v3_model(ckpt['model_config']).cuda().eval()
    ref.load_state_dict(ckpt['weights'],strict=True)
    y0=[ref(x).clamp(0,1) for _,x,_ in batches]
    basecfg,baseloss,_=resolve_version_preset('v3.0','WA-Full')
    for a in TRAIN:
        cfg,loss,_=resolve_version_preset('v3.0',a)
        assert loss==baseloss and vars(cfg)==dict(vars(basecfg),internal=a)
        torch.manual_seed(42)
        control=build_v3_model(basecfg)
        torch.manual_seed(42)
        variant=build_v3_model(cfg)
        assert all(torch.equal(x,variant.state_dict()[k]) for k,x in control.state_dict().items())
    summary={}
    for a in PROBES:
        cfg=dict(ckpt['model_config'],internal=a)
        net=build_v3_model(cfg).cuda().eval().requires_grad_(False)
        net.load_state_dict(ckpt['weights'],strict=True)
        rows=[]
        for i,(name,x,y) in enumerate(batches):
            pred=net(x).float().clamp(0,1)
            scores=ev.score_batch(pred,y)
            rows.append(dict(id=name,max_pixel_delta=(pred-y0[i]).abs().max().item(),
                             **{k:float(v[0]) for k,v in scores.items()}))
        maximum=max(r['max_pixel_delta'] for r in rows)
        if a=='Full':
            assert maximum<1e-6,maximum
        else:
            assert maximum>1e-6,(a,maximum)
        means={k:statistics.mean(r[k] for r in rows) for k in scores}
        summary[a]=dict(metrics=means,max_pixel_delta=maximum)
        print(a,means,maximum,flush=True)
        save(output/(a+'.json'),rows)
    save(output/'summary.json',dict(results=summary,checkpoint_sha256=sha(path),manifest_sha256=sha(test),
        epoch=60,n=89,precision='FP32',batch_size=1,identical_initial_state=TRAIN,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    archive(output)
if __name__=='__main__':
    main()
