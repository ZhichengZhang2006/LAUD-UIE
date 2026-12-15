"""Run from the LAUD-UIE repository root after unpacking the two server archives."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image

base = Path("runs_v3/ccmnet_laud_20261215")
out = Path("reports/ccmnet_laud_20261215")
out.mkdir(exist_ok=True,parents=True)
wa = Path("runs_v3/fixed4_v30")
here = Path(__file__).parent
paired = ["UIEB","UFO-120","EUVP-s","EUVP-d","LSUI"]
nr = ["C60","U45","EUVP"]
metrics = ["PSNR","SSIM","LPIPS","MSE_255","MSE_01","Score"]
others = ["UIQM","UCIQE","Entropy"]
rng = np.random.default_rng(42)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name,rows):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as file:
        w = csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def means(data):
    return {k:float(np.mean([r[k] for r in data],dtype=np.float64)) for k in data[0] if k!="id"}


def asset(p):
    assert p.is_file(),p
    return Path(os.path.relpath(p,out)).as_posix()


run = read(base/"results/run.json")
for filename,h in run["scripts"].items():
    path = here.parent/filename if filename=="model.py" else (here/filename if filename in ("audit.py","suite.py") else Path("laud_v3")/filename)
    assert sha(path)==h,filename
assert run["batch"]==1 and run["precision"]=="FP32" and run["size"]==256
assert run["weights"]["CCM"]=="85d3ade45ec6130d799055e64d2be62841c10e88506f7e7a0119a41294cf985c"
assert run["weights"]["WA_UIEB"]==sha(Path("runs_v3/ablation_v30/loss_refine/trio-lab/best.pt"))
summary,detail,intervals,checks,gallery = [],[],[],[],{}
for d in paired+nr:
    path=base/"results"/d
    meta=read(path/"summary.json")
    manifest=Path("manifests_v3")/d/"test.csv"
    assert sha(manifest)==meta["manifest_sha256"]
    with manifest.open(encoding="utf-8-sig") as file:
        rows=list(csv.DictReader(file))
    ids=[r["id"] for r in rows]
    n=len(ids)
    assert n==len(set(ids))==meta["n"]
    audit=read(base/(d+"_audit.json"))
    assert [a["id"] for a in audit]==ids
    res={k:read(path/(k+".json")) for k in ("CCM","WA_UIEB")}
    for k,records in res.items():
        assert [r["id"] for r in records]==ids
        for m,v in means(records).items():
            assert math.isfinite(v) and abs(meta[k][m]-v)<1e-9
        for r in records:
            if d in paired:
                assert abs(r["PSNR"]+10*math.log10(max(r["MSE_01"],1e-12)))<1e-5
                assert math.isclose(65025*r["MSE_01"],r["MSE_255"],rel_tol=2e-6)
                r["Score"]=r["PSNR"]+40*r["SSIM"]-15*r["LPIPS"]
    # Check the official, domain-specific archive separately from the frozen UIEB transfer control.
    ref=wa/"paired_metrics"/d/"fixed4" if d in paired else wa/"nr"/d
    old=read(ref/"per_image.json")
    prior=read(ref/"summary.json")
    assert prior["manifest_sha256"]==sha(manifest) and [r["id"] for r in old]==ids
    if d in nr:
        old=[dict(id=r["id"],**r["output"],**{"input_"+k:v for k,v in r["input"].items()}) for r in old]
    else:
        for r in old:
            r["Score"]=r["PSNR"]+40*r["SSIM"]-15*r["LPIPS"]
    res["WA_domain"]=old
    for k,v in prior["metrics"].items():
        assert abs(means(old)[k]-v)<1e-8
    imcheck = [k for k in old[0] if k.startswith("input_")]
    err=max((abs(a[k]-b[k]) for a,b in zip(old,res["CCM"]) for k in imcheck),default=0.)
    cross=wa/"transfer_UIEB"/d if d in paired[1:] else ref
    archive=read(cross/"summary.json")
    delta={}
    if d!="EUVP":
        assert archive["checkpoint_sha256"]==run["weights"]["WA_UIEB"]
        delta={k:meta["WA_UIEB"][k]-v for k,v in archive["metrics"].items()}
    print(d,"input error",err,"WA rerun minus archive",delta)
    seen=[i for i,a in enumerate(audit) if a["ccm_seen"]]
    clean=[i for i,a in enumerate(audit) if not a["ccm_seen"] and not a["wa_seen"]]
    assert len(clean)==(10 if d=="UIEB" else n)
    checks.append(dict(dataset=d,n=n,overlap_ccm=len(seen),overlap_wa=sum(bool(a["wa_seen"]) for a in audit),
                       input_max_abs_error=err,manifest_sha256=sha(manifest),**delta))
    groups=[(d,list(range(n)))]
    if d=="UIEB":
        groups.extend([("UIEB_unseen",clean),("UIEB_seen",seen)])
    if d=="EUVP-d":
        unique={}
        for i,a in enumerate(audit):
            unique.setdefault((a["input"],a["target"]),i)
        assert len(unique)==554
        groups.append(("EUVP-d_dedup",list(unique.values())))
    for label,idx in groups:
        for k,rr in res.items():
            summary.append(dict(dataset=label,model=k,n=len(idx),**means([rr[i] for i in idx])))
        if label in paired[1:]+["UIEB_unseen"]:
            draws=rng.integers(0,len(idx),size=(10000,len(idx)))
            for m in metrics:
                diff=np.array([res["CCM"][i][m]-res["WA_UIEB"][i][m] for i in idx])
                lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
                intervals.append(dict(dataset=label,metric=m,n=len(idx),CCM_minus_WA=diff.mean(),
                                      lo=lo,hi=hi,ccm_wins=int(((diff if m in ("PSNR","SSIM","Score") else -diff)>0).sum())))
    gallery[d]=[]
    for i,(r,a) in enumerate(zip(rows,audit)):
        line=dict(dataset=d,id=r["id"],CCM_train_match="|".join(a["ccm_seen"]),WA_UIEB_train_val_match="|".join(a["wa_seen"]))
        for k,rr in res.items():
            line.update({k+"_"+m:v for m,v in rr[i].items() if m!="id"})
        detail.append(line)
        f=r["id"]+".png"
        img=path/"images"/f
        with Image.open(img) as im:
            assert im.size==(256,256) and im.mode=="RGB"
            im.verify()
        src=manifest.parent/r["input"]
        assert sha(src)==a["input"]
        paths=[asset(src),asset(img)]
        if d in paired:
            target=manifest.parent/r["target"]
            assert sha(target)==a["target"]
            match=wa/"transfer_UIEB"/d if d!="UIEB" else Path("runs_v3/ablation_v30/loss_refine/trio-lab/eval")
            paths.extend([asset(match/"images"/f),asset(target)])
        else:
            paths.append(asset(ref/"images"/f))
        gallery[d].append([r["id"],i in seen,paths,[res["CCM"][i][m] for m in (metrics[:3] if d in paired else others)]])
for k in res:
    group=[r for r in summary if r["model"]==k and r["dataset"] in paired[1:]]
    for average in ("macro","micro"):
        summary.append(dict(dataset="transfer4_"+average,model=k,n=sum(r["n"] for r in group),
          **{m:float(np.average([r[m] for r in group],weights=[r["n"] if average=="micro" else 1 for r in group])) for m in metrics}))
write("summary",summary)
write("per_image",detail)
write("bootstrap",intervals)
write("checks",checks)
write("efficiency",[dict(model=k,**v) for k,v in run["efficiency"].items()])
data=dict(run=run,summary=summary,bootstrap=intervals,checks=checks)
(out/"results.json").write_text(json.dumps(data,allow_nan=False,indent=2))
template=here/"report.html"
if template.exists():
    payload=json.dumps(dict(**data,gallery=gallery),ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    (out/"index.html").write_text(template.read_text(encoding="utf8").replace("/*DATA*/",payload),encoding="utf8")
print("Verified",len(detail),"images")
