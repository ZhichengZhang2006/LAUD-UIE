"""Train for a fixed iteration budget. Test only the final checkpoint."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import os

import numpy as np
import torch

from loss import Objective
from model import CCMNet

VGG = os.environ.get("VGG19_WEIGHTS", str(Path.home() / "pre_trained_VGG/vgg19-dcbb9e9d.pth"))
SEED = 42
BATCH = 16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--smoke", action="store_true", help="UIEB training data only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vgg", default=VGG)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=args.resume)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    files = ["uieb800"] if args.smoke else ["uieb800", "synthetic2400"]
    digest = {s: hashlib.sha256(Path(s+".json").read_bytes()).hexdigest() for s in files+["r90"]}
    cache = torch.from_numpy(np.concatenate([np.load(s+".npy") for s in files])).cuda()
    assert cache.shape == (800 if args.smoke else 3200, 2, 256, 256, 3)
    model = CCMNet().to("cuda", memory_format=torch.channels_last)
    objective = Objective(args.vgg).to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
    ckpt = args.out/"last.pt"
    start = 0
    if args.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["manifests"] == digest
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
    print(dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), start=start,
               n=len(cache), params=sum(p.numel() for p in model.parameters()),
               steps=args.steps, batch=BATCH, seed=SEED, lr=1e-4, manifests=digest))
    epoch_steps = len(cache)//BATCH
    begin = time.monotonic()
    window = []
    for step in range(start+1, args.steps+1):
        epoch, idx = divmod(step-1, epoch_steps)
        if idx == 0 or step == start+1:
            gen = torch.Generator().manual_seed(SEED+epoch)
            ids = torch.randperm(len(cache), generator=gen).view(-1, BATCH).cuda()
        raw, ref = (cache.index_select(0, ids[idx]).float()/255.).permute(0, 1, 4, 2, 3).unbind(1)
        opt.zero_grad(set_to_none=True)
        pred = model(raw)
        terms = objective(pred, ref, raw)
        terms.sum().backward()
        if step == start+1:
            missing = [k for k,p in model.named_parameters() if p.grad is None]
            assert not missing, missing
            print("gradient norm", torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item())
        opt.step()
        window.append(terms.detach())
        save = step % 500 == 0 or step in (50, args.steps)
        if step in (start+1, start+10) or step % 50 == 0 or save:
            values = torch.stack(window).mean(0).cpu().tolist()
            if not np.isfinite(values).all():
                raise FloatingPointError((step, values))
            row = dict(step=step, loss=sum(values), l1=values[0], ssim_loss=values[1],
                       contrastive=values[2], samples=len(window)*BATCH,
                       sec_per_step=(time.monotonic()-begin)/(step-start),
                       peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps(row), flush=True)
            with (args.out/"train.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            window.clear()
        if save:
            tmp = args.out/"pending.pt"
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            step=step, manifests=digest), tmp)
            tmp.replace(ckpt)
    print("TRAIN_DONE", args.steps)


if __name__ == "__main__":
    main()
