"""Weighted gradient diagnostics on training images at the original EMA checkpoints."""
import sys,runpy,random,statistics
from pathlib import Path
from run import env,base,root,sha,read,here
import os,json
os.environ.update(env)
sys.path.insert(0,env['PYTHONPATH'])
import torch
import train_v3 as train
import losses_v3 as losses
from torch.nn import functional as F

def probe():
    cfg=read(base/'config.json')
    data=train.ManifestDataset256('manifests_v3/UIEB/train.csv',augment=False)
    ids=random.Random(42).sample(range(len(data)),96)
    lc=losses.LossV3Config(**cfg['loss_config'])
    crit=losses.DualDomainLoss(lc).cuda()
    report={'train_ids':[data.rows[i]['id'] for i in ids],'epochs':{},'hashes':{},'precision':'BF16 autocast + FP32 loss','microbatch':4}
    for epoch in [10,60,150]:
        p=base/'candidates'/f'epoch_{epoch:04d}.pt'
        report['hashes'][epoch]=sha(p)
        ck=torch.load(p,map_location='cpu',weights_only=False)
        net=train.build_v3_model(ck['model_config']).cuda().train()
        net.load_state_dict(ck['weights'],strict=True)
        pars=list(net.parameters())
        fieldids=[i for i,(k,v) in enumerate(net.named_parameters()) if k.startswith('head.field.')]
        assert fieldids
        records=[]
        for start in range(0,len(ids),4):
            items=[data[i] for i in ids[start:start+4]]
            x,y=[torch.stack([r[k] for r in items]).cuda() for k in ('input','target')]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(x,aux=True)
            pred=out['image'].float();raw=out['raw'].float()
            lp=crit.lpips_scale_for_epoch(epoch)
            terms={
              'charb':lc.charb_weight*((pred-y).square()+1e-6).sqrt().mean(),
              'ssim':lc.ssim_weight*(1-losses.ssim_gaussian(pred,y,crit.ssim_kernel)).mean(),
              'mse':lc.mse_weight*(pred-y).square().mean(),
              'fft':lc.fft_weight*losses.fft_loss(pred,y),
              'lab':lc.lab_weight*(crit._normalized_lab(pred)-crit._normalized_lab(y)).abs().mean(),
              'lpips':lc.lpips_weight*lp*crit.perceptual(pred,y,normalize=True).mean(),
              'range':lc.range_weight*(F.relu(-raw)+F.relu(raw-1)).mean(),
              'tv':lc.tv_weight*out['field_tv'].float()}
            total=sum(terms.values())
            with torch.no_grad():
                torch.testing.assert_close(total,crit(out,y,lp)[0],rtol=2e-5,atol=1e-7)
            def grad(loss):
                gs=torch.autograd.grad(loss,pars,allow_unused=True,retain_graph=True)
                g=[torch.zeros_like(p) if v is None else v for p,v in zip(pars,gs)]
                return torch.cat([v.flatten() for v in g]),torch.cat([g[i].flatten() for i in fieldids])
            g,fg=grad(total)
            stats={}
            for k,t in terms.items():
                a,b=grad(t)
                stats[k]={'scalar_pct':(100*t/total).item(),'norm_pct':(100*a.norm()/g.norm()).item(),
                          'field_pct':(100*b.norm()/fg.norm()).item(),
                          'alignment':F.cosine_similarity(g,a,dim=0).item()}
                if k=='charb':gc=a
                if k in ('mse','lab','fft'):
                    stats[k]['cosine_charb']=F.cosine_similarity(gc,a,dim=0).item()
            records.append(dict(terms=stats,mean_field_tv=out['field_tv'].item(),out_of_range_pct=((raw<0)|(raw>1)).float().mean().item()*100))
        report['epochs'][epoch]=records
        print(epoch,[(k,round(statistics.median(r['terms'][k]['norm_pct'] for r in records),5)) for k in terms],flush=True)
    (here/'probe.json').write_text(json.dumps(report,allow_nan=False))
    print(sha(here/'probe.json'))
if __name__=='__main__':
    train.main=probe  # Reuse exactly the loss implementation used by the original server run.
    runpy.run_path('dft.py',run_name='__main__')
