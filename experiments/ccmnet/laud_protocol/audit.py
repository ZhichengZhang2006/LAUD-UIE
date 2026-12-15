"""Check test file identity and training overlap without changing the manifests."""
import csv
import hashlib
import json
from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = Path(os.environ.get("LAUD_ROOT", ".")).resolve()
FIXED = ROOT / "fixed4_s42" if (ROOT / "fixed4_s42").exists() else ROOT
DOMAINS = {"UIEB":89, "UFO-120":120, "EUVP-s":219, "EUVP-d":555, "LSUI":428,
           "C60":60, "U45":45, "EUVP":330}
NR = {"C60", "U45", "EUVP"}


def manifest(d):
    return (ROOT if d == "UIEB" else FIXED) / "manifests_v3" / d / "test.csv"


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def signature(data):
    # Match prepare.py's cache format for training-overlap screening only.
    x = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.resize(x, (256,256), interpolation=cv2.INTER_AREA)[:,:,::-1]
    return digest(rgb.tobytes())


def main():
    cv2.setNumThreads(1)
    ccm = set()
    for s in ["uieb800","synthetic2400"]:
        cache = np.load("../"+s+".npy", mmap_mode="r")
        for pair in cache:
            ccm.update(digest(im) for im in pair)
    wa = set()
    with ThreadPoolExecutor(5) as pool:
        for split in ("train","val"):
            p = manifest("UIEB").with_name(split+".csv")
            files = [p.parent/r[k] for r in rows(p) for k in ("input","target")]
            wa.update(pool.map(lambda x: signature(x.read_bytes()), files))
        for d, n in DOMAINS.items():
            m = manifest(d)
            ref = ROOT/"images.sha256" if d=="UIEB" else FIXED/(d+".sha256")
            if not ref.is_file():
                ref = ROOT/'manifests_v3/hashes'/(d+'.sha256')
            expected = {line[66:]:line[:64] for line in ref.read_text().splitlines()}
            def inspect(r):
                item = dict(id=r["id"], ccm_seen=[], wa_seen=[])
                for k in ("input","target"):
                    if not r.get(k):
                        continue
                    b = (m.parent/r[k]).read_bytes()
                    item[k] = digest(b)
                    assert item[k] == expected[r[k].removeprefix("../../")], (d,r[k])
                    h = signature(b)
                    if h in ccm:
                        item["ccm_seen"].append(k)
                    if h in wa:
                        item["wa_seen"].append(k)
                return item
            checked = list(pool.map(inspect, rows(m)))
            assert len(checked)==len({r["id"] for r in checked})==n
            Path(d+"_audit.json").write_text(json.dumps(checked,indent=2))
            print(d,n,"CCM train / WA train+val",*[sum(bool(r[k]) for r in checked)
                                                    for k in ("ccm_seen","wa_seen")],flush=True)


if __name__ == "__main__":
    main()
