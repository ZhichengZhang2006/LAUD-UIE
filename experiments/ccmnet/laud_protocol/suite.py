"""Frozen CCM-Net and WaveAxial UIEB transfer evaluation with LAUD-UIE v3."""
import gc
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from audit import DOMAINS, FIXED, NR, manifest, rows
from data_v3 import sha256, ManifestDataset256
from metrics_v3 import EvaluatorV3, profile_efficiency
from model_v3 import build_v3_model
from underwater_metrics_v3 import score_underwater

sys.path.insert(0, str(Path("..").resolve()))
from model import CCMNet


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def quality(rgb, entropy):
    result = score_underwater(rgb)
    if entropy:
        # Same 8-bit luminance histogram as eval_nr_v3.cpython-312.pyc.
        im = np.clip(rgb,0.,1.).astype(np.float64)
        y = np.round((.299*im[...,0]+.587*im[...,1]+.114*im[...,2])*255).clip(0,255).astype(np.uint8)
        h = np.bincount(y.ravel(),minlength=256).astype(np.float64)
        p = h[h>0]/h.sum()
        result["Entropy"] = float(-np.sum(p*np.log2(p)))
    return result


def inputs(d):
    path = manifest(d)
    if d not in NR:
        dataset = ManifestDataset256(path, augment=False, allow_scaled_pair=d=="UFO-120",cache_in_ram=False)
        yield from DataLoader(dataset,batch_size=1,num_workers=0,shuffle=False)
    else:
        for r in rows(path):
            with Image.open(path.parent/r["input"]) as im:
                a = np.array(im.convert("RGB").resize((256,256), Image.Resampling.BILINEAR))
            x = torch.from_numpy(a.transpose(2,0,1).copy()).float().div_(255.)
            yield dict(id=[r["id"]],input=x[None])


def load(key):
    if key=="CCM":
        file = Path("../formal/last.pt")
        ck = torch.load(file,map_location="cpu",weights_only=True)
        assert ck["step"]==20000
        assert all(sha256("../"+s+".json")==h for s,h in ck["manifests"].items())
        model = CCMNet()
        model.load_state_dict(ck["model"], strict=True)
    else:
        file = FIXED/"UIEB.pt" if (FIXED/"UIEB.pt").exists() else FIXED/"weights/fixed4/UIEB.pt"
        assert sha256(file)=="5878ebc306e567640c99b07a8c53e1f90c8016bd6fd02c84c7e8feb17e4775cb"
        ck = torch.load(file,map_location="cpu",weights_only=False)
        assert ck["epoch"]==60
        model = build_v3_model(ck["model_config"])
        model.load_state_dict(ck["weights"],strict=True)
    return model.cuda().eval().requires_grad_(False),sha256(file)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    out = Path("results")
    out.mkdir(exist_ok=True)
    keys = ["CCM","WA_UIEB"]
    info = dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                batch=1,precision="FP32",size=256,efficiency={},weights={},
                scripts={p.name:sha256(p) for p in [*Path(".").glob("*.py"),Path("../model.py")]})
    for k in keys:
        model, info["weights"][k] = load(k)
        info["efficiency"][k] = profile_efficiency(model,"cuda",256)
        print(k,info["efficiency"][k])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save(out/"run.json",info)
    models = {k:load(k)[0] for k in keys}
    metric = EvaluatorV3("cuda")
    for d,n in DOMAINS.items():
        sub = out/d
        sub.mkdir(exist_ok=True)
        if (sub/"summary.json").exists():
            raise FileExistsError(sub)
        extra = d in NR or d in ("EUVP-s","EUVP-d")
        records = {k:[] for k in keys}
        (sub/"images").mkdir(exist_ok=True)
        for j,b in enumerate(inputs(d),1):
            id_ = b["id"][0]
            assert Path(id_).name==id_
            x = b["input"].cuda()
            if d not in NR:
                y = b["target"].cuda()
            if extra:
                source = quality(b["input"][0].permute(1,2,0).numpy(),d in NR)
            for k,model in models.items():
                pred = model(x).float().clamp(0.,1.)
                row = dict(id=id_)
                if d not in NR:
                    row.update({name:float(value[0]) for name,value in metric.score_batch(pred,y).items()})
                rgb = pred[0].permute(1,2,0).cpu().numpy()
                assert np.isfinite(rgb).all()
                if extra:
                    row.update(quality(rgb,d in NR))
                    row.update({"input_"+m:v for m,v in source.items()})
                records[k].append(row)
                if k=="CCM":
                    Image.fromarray((rgb*255).round().astype(np.uint8)).save(sub/"images"/(id_+".png"),compress_level=1)
            if j%100==0:
                print(d,j)
        summary = dict(domain=d,n=n,manifest_sha256=sha256(manifest(d)))
        for k,rec in records.items():
            assert len(rec)==n
            save(sub/(k+".json"),rec)
            summary[k] = {m:float(np.mean([r[m] for r in rec])) for m in rec[0] if m!="id"}
        save(sub/"summary.json",summary)
        print(summary)
    print("DONE")


if __name__=="__main__":
    main()
