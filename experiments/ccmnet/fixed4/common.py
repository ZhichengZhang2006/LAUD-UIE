"""Fixed-four run for CCM-Net, executed from the LAUD-UIE repository root."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(HERE),str(HERE.parent),str(ROOT/"laud_v3")]
WORK = Path("runs_v3/ccmnet_fixed4_20261217")
REPORT = Path("reports/ccmnet_fixed4_20261217")
TRAIN = ("UIEB","UFO-120","EUVP-s","EUVP-d")
SPEC = {d:c for d,c in json.loads(Path("weights/fixed4/protocol.json").read_bytes()).items()
        if c["source"] in TRAIN}
assert set(SPEC)==set(TRAIN)|{"C60","U45","EUVP"}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(p)


def tests(d):
    return [k for k,c in SPEC.items() if c['source']==d]


def manifest(d,split="test"):
    p=Path("manifests_v3")/d/(split+".csv")
    assert sha(p)==SPEC[d]["splits"][split],p
    return p


def rows(d,split):
    with manifest(d,split).open(encoding="utf-8-sig") as f:
        r=list(csv.DictReader(f))
    assert len(r)==len({a['id'] for a in r})==SPEC[d]['counts'][split]
    return r
