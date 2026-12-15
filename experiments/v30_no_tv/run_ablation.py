"""Sequential seven-term UIEB study on the HVI server, from the project root."""
from pathlib import Path
import hashlib, json, os, runpy, subprocess, sys, tarfile, time

code = Path(__file__).resolve().parent
root = Path("runs_v3/ablation_v30")
dest = root/"no_tv"
internal = root/"internal/source"
masks = ["NoHF","NoFiLM","NoPolar","NoCross"]
arms = ["WA-Full",*masks,"WA-Base","WA+Attn","WA+Attn+HVIWave"]
env = dict(os.environ, OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", PYTHONDONTWRITEBYTECODE="1")
def read(p):
    return json.loads(p.read_bytes())

def save(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(a,d):
    ref=read(root/"UIEB/WA-Full/config.json")
    c=read(d/"config.json")
    assert c["arm"]==a and c["loss_preset"]=="no-tv" and c["eval_every"]==10
    assert c["loss_config"]==dict(ref["loss_config"],tv_weight=0.,charb_on_raw=False)
    assert all(c[k]==v for k,v in ref.items() if k not in ("model_config","arm","loss_config","efficiency"))
    old=root/("internal/UIEB" if a in masks else "UIEB")/a/"config.json"
    if old.exists():
        assert c["model_config"]==read(old)["model_config"]
    else:
        assert a not in masks
    assert len(read(d/"train_history.json"))==150 and len(read(d/"val_history.json"))==15
    e=read(d/"summary.json")["selected_epoch"]
    assert sha(d/"best.pt")==sha(d/"candidates"/f"epoch_{e:04}.pt")
    ev=read(d/"eval/summary.json")
    assert ev["arm"]==a and ev["selected_epoch"]==e and ev["n"]==89
    assert ev["checkpoint_sha256"]==sha(d/"best.pt")
    assert len(list((d/"eval/images").glob("*.png")))==89

def train():
    # Preload the frozen mask-aware model only for the four internal masks.
    a=sys.argv[sys.argv.index("--arm")+1]
    if a in masks:
        sys.path.insert(0,str(internal.resolve()))
        import model_v3
        assert Path(model_v3.__file__).parent==internal.resolve()
    sys.path.insert(0,str(code))
    import train_v3, losses_v3
    assert Path(train_v3.__file__).parent==Path(losses_v3.__file__).parent==code
    if a in masks:
        train_v3.ARM_PRESETS[a]={"model":dict(train_v3.ARM_PRESETS["WA-Full"]["model"],internal=a),"loss":{}}
    m,l,_=train_v3.resolve_version_preset("v3.0",a,loss="no-tv")
    assert vars(l)==dict(read(root/"UIEB/WA-Full/config.json")["loss_config"],tv_weight=0.,charb_on_raw=False)
    runpy.run_path("dft.py",run_name="__main__")

def main():
    import fcntl
    dest.mkdir(exist_ok=True)
    lock=(dest/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(complete=[],started=time.time())
    def status(stage,arm=None):
        state.update(stage=stage,arm=arm,updated=time.time())
        save(dest/"status.json",state)
        print(time.ctime(),stage,arm,flush=True)
    def execute(path,*args):
        with path.open("a") as log:
            subprocess.run([sys.executable,"-u","-B",*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    def pack(d):
        archive=dest/(d.name+".tar")
        with tarfile.open(archive,"w") as tf:
            tf.add(d,arcname=d.name)
        save(dest/(d.name+".verified.json"),dict(sha256=sha(archive),
            files={p.relative_to(d).as_posix():sha(p) for p in d.rglob("*") if p.is_file()}))
    try:
        status("preflight")
        assert Path("DATA_VERIFIED").exists() and sha(Path("dft.py"))=="bedfc782d43bb7665a47fda9639cbdf1f700f7590b6555346580d1e42fb2c0a1"
        p=read(root/"internal/protocol.json")
        for f in ["model_v3.py","metrics_v3.py","data_v3.py","eval_v3.py"]:
            assert sha(code/f)==p["source_sha256"][f]
            assert sha(internal/f)==p["internal_sha256"][f]
        for k,v in p["manifest_sha256"].items():
            assert sha(Path("manifests_v3/UIEB")/(k+".csv"))==v
        save(dest/"protocol.json",dict(arms=arms,seed=42,epochs=150,loss="no-tv",probes=p["probes"],
              hashes={f.name:sha(f) for f in code.glob("*.py")},manifest_sha256=p["manifest_sha256"]))
        if "--after-refine" in sys.argv:
            status("waiting")
            while read(root/"loss_refine/state.json")["stage"] not in ["done","failed"]:
                time.sleep(35)
        for a in arms:
            d=dest/"UIEB"/a
            d.mkdir(exist_ok=True,parents=True)
            if not (d/"COMPLETE").exists():
                assert not (d/"last.pt").exists(), "Inspect interrupted run before restarting"
                status("train",a)
                execute(d/"train.log",code/"run_ablation.py","train","--version","v3.0","--arm",a,
                        "--loss","no-tv","--domain","UIEB","--output",d,"--manifest-dir","manifests_v3",
                        "--epochs",150,"--seed",42,"--batch-size",4,"--grad-accum",2,"--eval-every",10,
                        "--amp","--cudagraph")
            if not (d/"eval/summary.json").exists():
                status("eval",a)
                execute(d/"eval.log",(internal if a in masks else code)/"eval_v3.py","--domain","UIEB",
                        "--manifest","manifests_v3/UIEB/test.csv","--checkpoint",d/"best.pt",
                        "--output",d/"eval","--save-images",89)
            verify(a,d)
            if not (dest/(a+".verified.json")).exists():
                pack(d)
            state["complete"].append(a)
            status("verified",a)
        status("measure")
        diag=dest/"diagnostics"
        diag.mkdir(exist_ok=True)
        execute(diag/"measure.log",code/"measure_ablation.py")
        pack(diag)
        state["complete"].append("diagnostics")
        status("done")
    except Exception:
        status("failed",state.get("arm"))
        raise

if __name__=="__main__":
    if sys.argv[1:2]==["train"]:
        sys.argv.pop(1)
        train()
    else:
        main()
