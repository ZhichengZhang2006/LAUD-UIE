"""Independent DSW-Net runs using WaveAxial v3.0 fixed-four training settings."""
import argparse
import json
import math
import time
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.models.vgg import make_layers, cfgs

import fourier
import sfw
from cache import SPEC, TRAIN, dataset
from data_v3 import sha256
from metrics_v3 import EvaluatorV3, select_best_epoch
from ssim_loss import SSIMLoss
from train_v3 import (EMA, VERSION_DEFAULTS, atomic_torch, atomic_json, update_lr,
                      evaluate_loader, capture_train_graph)

VGG = Path(os.environ.get("VGG19_WEIGHTS", str(Path.home() / "pre_trained_VGG/vgg19-dcbb9e9d.pth")))
DEFAULT = VERSION_DEFAULTS['v3.0']


class Wavelet(sfw.DWTForward):
    @torch.autocast('cuda', enabled=False)
    def forward(self,x):
        return super().forward(x.float())


class Reconstruction(sfw.DWTInverse):
    @torch.autocast('cuda', enabled=False)
    def forward(self,coeffs):
        lo, hi = coeffs
        return super().forward((lo.float(), [v.float() for v in hi]))


original_frequency = sfw.FFTConv.forward


@torch.autocast('cuda', enabled=False)
def frequency_forward(self,x):
    return original_frequency(self,x.float())


class Network(sfw.SFWnet):
    def forward(self,x,aux=False):
        pred = super().forward(x).float()
        return (pred,x) if aux else pred


def build():
    fourier.install()
    sfw.DWTForward, sfw.DWTInverse = Wavelet, Reconstruction
    sfw.FFTConv.forward = frequency_forward
    return Network()


class Loss(nn.Module):
    taps = {1: 1/32, 6: 1/16, 11: 1/8, 20: 1/4, 29: 1.0}

    def __init__(self):
        super().__init__()
        self.ssim = SSIMLoss(loss_weight=3.)
        self.features = make_layers(cfgs['E'])[:30]
        ck = torch.load(VGG, map_location='cpu', weights_only=True)
        self.features.load_state_dict({k: ck['features.'+k] for k in self.features.state_dict()})
        self.features.eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self, pred, ref, raw):
        a = (pred - self.mean) / self.std
        pair = (torch.cat([ref, raw]) - self.mean) / self.std
        ratio = 0.
        for i, layer in enumerate(self.features):
            a, pair = layer(a), layer(pair)
            if i in self.taps:
                p, n = pair.chunk(2)
                ratio = ratio + self.taps[i] * F.l1_loss(a, p) / (F.l1_loss(a, n) + 1e-7)
        return torch.stack([4 * F.l1_loss(pred, ref), self.ssim(pred, ref), .15 * ratio])


class Criterion(Loss):
    def forward(self, pair, ref, unused):
        pred,raw = pair
        terms = super().forward(pred,ref,raw)
        total = terms.sum()
        return total, dict(loss=total.detach(), l1=terms[0].detach(),
                           ssim=terms[1].detach(), contrast=terms[2].detach())


def choose(history):
    return select_best_epoch([r for r in history if r['epoch'] >= 40], .15)


def train(d, smoke):
    cfg = SPEC[d]
    out = Path('smoke' if smoke else 'runs')/d
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(cfg['seed'])
    assert sha256(VGG).startswith('dcbb9e9d')
    hashes = {p:sha256(p) for p in ('train.py','train_v3.py','cache.py','data_v3.py',
                                     'fourier.py','sfw.py','ssim_loss.py','metrics_v3.py','losses_v3.py')}
    ds, val = dataset(d,'train'), dataset(d,'val')
    loader = DataLoader(Subset(ds,range(24)) if smoke else ds, batch_size=cfg['batch_size'],
                        shuffle=True,drop_last=True,pin_memory=True)
    valid = DataLoader(Subset(val,range(8)) if smoke else val, batch_size=8, pin_memory=True)
    model = build().cuda()
    ema = EMA(model,decay=DEFAULT['ema_decay'])
    opt = torch.optim.AdamW([dict(params=model.parameters(),base_lr=cfg['lr'])],
                            lr=cfg['lr'],betas=DEFAULT['betas'],weight_decay=cfg['weight_decay'],fused=True)
    criterion = Criterion().to('cuda',memory_format=torch.channels_last)
    metric = EvaluatorV3()
    last = out/'last.pt'
    history, log = [], []
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=True)
        assert state['hashes']==hashes and state['config']==cfg
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        ema.load_state_dict(state['ema'])
        history, log = state['history'], state['log']
    # Warm-up and graph capture must not contribute to BatchNorm statistics.
    buffers = [b.clone() for b in model.buffers()]
    graph, sx, sy, unused, stats = capture_train_graph(model,criterion,opt,cfg['batch_size'],
                                                      cfg['grad_accum'],True)
    for b,v in zip(model.buffers(),buffers):
        b.copy_(v)
    if last.exists():
        ds.rng.setstate(state['augment'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['gpu_rng'])
        del state
    print(d,'start',len(log)+1,'steps/epoch',len(loader),'params',sum(p.numel() for p in model.parameters()))
    epochs = smoke or cfg['epochs']
    for epoch in range(len(log)+1, epochs+1):
        model.train()
        torch.cuda.synchronize()
        begin = time.monotonic()
        opt.zero_grad(set_to_none=False)
        totals = torch.zeros(len(stats),device='cuda')
        for step,batch in enumerate(loader,1):
            sx.copy_(batch['input'],non_blocking=True)
            sy.copy_(batch['target'],non_blocking=True)
            graph.replay()
            totals += torch.stack(list(stats.values()))
            if step % cfg['grad_accum']==0 or step==len(loader):
                update_lr(opt,epoch-1+step/len(loader),cfg['epochs'])
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if epoch==1 and step==2:
                    assert all(p.grad is not None for p in model.parameters())
                    assert torch.isfinite(norm) and norm > 0
                    print('gradient norm',norm.item())
                opt.step()
                opt.zero_grad(set_to_none=False)
                ema.update(model)
        values = (totals/len(loader)).tolist()
        if not all(map(math.isfinite,values)):
            raise FloatingPointError((epoch,values))
        row = dict(epoch=epoch,sec=time.monotonic()-begin,**dict(zip(stats,values)))
        log.append(row)
        print(d,row)
        if epoch % cfg['eval_every']==0 or epoch==epochs:
            scores = evaluate_loader(ema.model,valid,metric)
            path = out/f'epoch_{epoch:04d}.pt'
            atomic_torch(dict(epoch=epoch,domain=d,weights=ema.model.state_dict(),val=scores),path)
            history.append(dict(epoch=epoch,val=scores,sha256=sha256(path)))
            print('VAL',history[-1])
        if epoch%5==0 or epoch in (1,epochs):
            atomic_torch(dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                              hashes=hashes,config=cfg,history=history,log=log,augment=ds.rng.getstate(),
                              cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),last)
        atomic_json(log,out/'train_history.json')
        atomic_json(history,out/'val_history.json')
    if not smoke:
        assert [r['epoch'] for r in history]==[i for i in range(1,epochs+1) if i%10==0 or i==epochs]
        best = choose(history)
        assert best['sha256']==sha256(out/('epoch_%04d.pt'%best['epoch']))
        atomic_json(dict(config=cfg,hashes=hashes,history=history,best=best),out/'selection.json')
        print('SELECTED',d,best)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('domain',choices=TRAIN)
    parser.add_argument('--smoke',type=int,default=0)
    args=parser.parse_args()
    train(args.domain,args.smoke)
