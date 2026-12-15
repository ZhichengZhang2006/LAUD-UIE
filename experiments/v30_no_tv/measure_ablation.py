"""Compare validation-selected models, matched epoch 60, and frozen E60 interventions."""
from run_ablation import *
sys.path.insert(0,str(internal.resolve()))
import torch
from data_v3 import ManifestDataset256
from metrics_v3 import EvaluatorV3
from model_v3 import build_v3_model, haar_dwt

@torch.inference_mode()
def main():
    protocol=read(dest/'protocol.json')
    test=Path('manifests_v3/UIEB/test.csv')
    assert sha(test)==protocol['manifest_sha256']['test']
    data=ManifestDataset256(test,augment=False)
    batches=[(item['id'],item['input'][None].cuda(),item['target'][None].cuda()) for item in data]
    assert len(batches)==89
    out=dest/'diagnostics'
    ev=EvaluatorV3('cuda')
    for mode,groups in [('selected',arms),('epoch60',arms),('frozen',protocol['probes'])]:
        results={}
        for a in groups:
            path=dest/'UIEB'/('WA-Full' if mode=='frozen' else a)
            weight=path/('best.pt' if mode=='selected' else 'candidates/epoch_0060.pt')
            ck=torch.load(weight,map_location='cpu',weights_only=False)
            assert ck['loss_preset']=='no-tv'
            cfg=ck['model_config'].copy()
            if mode=='frozen':
                cfg['internal']=a
            net=build_v3_model(cfg).cuda().eval()
            net.load_state_dict(ck['weights'],strict=True)
            rows=[]
            for name,x,y in batches:
                pred=net(x).float().clamp(0,1)
                val=ev.score_batch(pred,y)
                l,h=haar_dwt(pred)
                ll,hh=haar_dwt(y)
                rows.append(dict(id=name,HF=(h-hh).abs().mean().item(),LL=(l-ll).abs().mean().item(),
                                 **{k:v[0] for k,v in val.items()}))
            results[a]=dict(epoch=ck['epoch'],sha256=sha(weight),rows=rows)
            print(mode,a,ck['epoch'],len(rows),flush=True)
        save(out/(mode+'.json'),results)
    save(out/'protocol.json',protocol)

if __name__=='__main__':
    main()
