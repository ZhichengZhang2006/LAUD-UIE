"""Independent fresh initialization per domain with resumable epoch boundaries."""
import math
import sys
import time
from pathlib import Path
from common import HERE, ROOT, SPEC, TRAIN, WORK, read, save, sha
from prepare import dataset
import torch
from torch.utils.data import DataLoader
from loss import Objective
from model import CCMNet
from train_v3 import EMA, update_lr, atomic_torch, evaluate_loader, capture_train_graph
from metrics_v3 import EvaluatorV3, select_best_epoch


class Net(CCMNet):
    def forward(self,x,aux=False):
        pred=super().forward(x).float()
        return (pred,x) if aux else pred


class Loss(Objective):
    def forward(self,pair,ref,unused):
        terms=super().forward(pair[0],ref,pair[1])
        total=terms.sum()
        return total,dict(loss=total.detach(),l1=terms[0].detach(),ssim_loss=terms[1].detach(),
                          contrastive=terms[2].detach())


def choose(history):
    return select_best_epoch([r for r in history if r['epoch']>=40],.15)


def train(d):
    assert d in TRAIN
    out=WORK/d
    out.mkdir(exist_ok=True,parents=True)
    epochs=SPEC[d]['epochs']
    torch.set_num_threads(4)
    torch.manual_seed(42)
    weights=Path(torch.hub.get_dir())/'checkpoints/vgg19-dcbb9e9d.pth'
    assert sha(weights)=='dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'
    scripts=[HERE/p for p in ('train_domain.py','common.py','prepare.py')]
    scripts.extend(HERE.parent/p for p in ('model.py','loss.py'))
    scripts.extend(ROOT/'laud_v3'/p for p in ('train_v3.py','metrics_v3.py','data_v3.py','losses_v3.py'))
    config=dict(domain=d,protocol=SPEC[d],seed=42,batch=4,accum=2,lr=.0003,wd=.0001,betas=[.9,.99],
                ema=.998,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                code={p.name:sha(p) for p in scripts},cache=read(WORK/'cache'/d/'verified.json')['cache'])
    ds=dataset(d,'train')
    val=dataset(d,'val')
    loader=DataLoader(ds,batch_size=4,shuffle=True,drop_last=True,pin_memory=True)
    valid=DataLoader(val,batch_size=8,pin_memory=True)
    model=Net().to('cuda',memory_format=torch.channels_last)
    ema=EMA(model,.998)
    opt=torch.optim.AdamW([dict(params=model.parameters(),base_lr=.0003)],lr=.0003,
                          betas=(.9,.99),weight_decay=.0001,fused=True)
    criterion=Loss(weights).to('cuda',memory_format=torch.channels_last)
    metric=EvaluatorV3()
    last=out/'last.pt'
    history,log=[],[]
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        assert ck['config']==config
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        ema.load_state_dict(ck['ema'])
        history,log=ck['history'],ck['log']
    save(out/'config.json',config)
    buffers=[b.clone() for b in model.buffers()]
    graph,x,y,_,stats=capture_train_graph(model,criterion,opt,4,2,True)
    for b,v in zip(model.buffers(),buffers):
        b.copy_(v)
    if last.exists():
        ds.rng.setstate(ck['augment'])
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['gpu_rng'])
        del ck
    print('START',d,'after_epoch',len(log),'batches_per_epoch',len(loader))
    for epoch in range(len(log)+1,epochs+1):
        model.train()
        torch.cuda.synchronize()
        start=time.monotonic()
        opt.zero_grad(set_to_none=False)
        totals=torch.zeros(len(stats),device='cuda')
        for i,b in enumerate(loader,1):
            x.copy_(b['input'],non_blocking=True)
            y.copy_(b['target'],non_blocking=True)
            graph.replay()
            totals+=torch.stack(list(stats.values()))
            if i%2==0 or i==len(loader):
                update_lr(opt,epoch-1+i/len(loader),epochs)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if epoch==1 and i==2:
                    assert torch.isfinite(norm) and norm>0 and all(p.grad is not None for p in model.parameters())
                    print('gradient norm',norm.item())
                opt.step()
                opt.zero_grad(set_to_none=False)
                ema.update(model)
            if i%100==0 or i==len(loader) or (epoch==1 and i==10):
                scores=dict(zip(stats,(totals/i).tolist()))
                if not all(map(math.isfinite,scores.values())):
                    raise FloatingPointError(scores)
                row=dict(domain=d,epoch=epoch,epochs=epochs,batch=i,total=len(loader),updates=ema.updates,
                         sec=time.monotonic()-start,lr=opt.param_groups[0]['lr'],**scores)
                save(out/'progress.json',row)
                print(row)
        log.append(row)
        if epoch%10==0 or epoch==epochs:
            val_scores=evaluate_loader(ema.model,valid,metric)
            if not all(map(math.isfinite,val_scores.values())):
                raise FloatingPointError(val_scores)
            p=out/f'epoch_{epoch:04d}.pt'
            atomic_torch(dict(epoch=epoch,domain=d,weights=ema.model.state_dict(),val=val_scores),p)
            history.append(dict(epoch=epoch,val=val_scores,sha256=sha(p)))
            print('VAL',history[-1])
        atomic_torch(dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                          config=config,history=history,log=log,augment=ds.rng.getstate(),
                          cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),last)
        save(out/'train_history.json',log)
        save(out/'val_history.json',history)
    assert [r['epoch'] for r in history]==sorted(set(range(10,epochs+1,10))|{epochs})
    best=choose(history)
    assert sha(out/('epoch_%04d.pt'%best['epoch']))==best['sha256']
    save(out/'selection.json',best)
    print('SELECTED',d,best)


if __name__=='__main__':
    train(sys.argv[1])
