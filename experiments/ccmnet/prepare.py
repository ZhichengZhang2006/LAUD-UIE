"""Prepare reproducible, paired RGB uint8 caches and source manifests."""
import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

import cv2
import numpy as np

SIZE = 256
SEED = 42
SHARDS = [0, 6, 12, 18, 24, 25, 31, 37, 43, 49]
cv2.setNumThreads(1)


def rgb(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    assert im is not None
    return cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def save(name, rows, pixels):
    assert len(rows) == len(pixels)
    np.save(name+".npy", pixels)
    Path(name+".json").write_text(json.dumps(rows, indent=2))
    print(name, pixels.shape, flush=True)


def uieb(root):
    files = sorted(root.glob("*/input/*.png"))
    assert len(files) == len({p.name for p in files}) == 890

    def read(path):
        target = path.parent.parent/"GT"/path.name
        pair = np.stack([rgb(p.read_bytes()) for p in (path, target)])
        return dict(input=str(path), target=str(target),
                    hashes=[hashlib.sha256(im).hexdigest() for im in pair]), pair

    with ThreadPoolExecutor(6) as pool:
        samples = list(pool.map(read, files))
    rng = random.Random(SEED)
    for attempt in range(1000):
        rng.shuffle(samples)
        rows, pairs = zip(*samples)
        train = {h for row in rows[:800] for h in row["hashes"]}
        test = {h for row in rows[800:] for h in row["hashes"]}
        if not train.intersection(test):
            print("accepted split", attempt+1)
            break
        print("rejected split", attempt+1, "cross-split duplicates", len(train & test))
    else:
        raise RuntimeError("No disjoint split found")
    save("uieb800", rows[:800], np.stack(pairs[:800]))
    save("r90", rows[800:], np.stack(pairs[800:]))


def synthetic():
    import pyarrow.parquet as pq

    meta = sorted(json.loads(Path("files.json").read_text()), key=lambda r:r["path"])
    images = np.empty((2400, 2, SIZE, SIZE, 3), dtype=np.uint8)
    rows = []
    for group, i in enumerate(SHARDS):
        path = Path(f"shards/{i:02}.parquet")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == meta[i]["lfs"]["oid"]
        table = pq.read_table(path)
        # 14,490 contiguous pairs split over 50 shards, with 290 rows
        # in each of the first 40 shards and 289 in each of the last ten.
        assert len(table) == (290 if i < 40 else 289)
        offset = 289*i + min(40, i)
        valid = [k for k in range(len(table)) if (offset+k)//1449 == group]
        ids = random.Random(SEED+group).sample(valid, 240)
        means = []
        for k in ids:
            a, b = (table[c][k].as_py() for c in ("conditioning_image", "image"))
            assert a["path"] == b["path"]
            x, y = rgb(a["bytes"]), rgb(b["bytes"])
            images[len(rows)] = (x, y)
            means.append(x.mean((0, 1)))
            rows.append(dict(group=group, shard=i, index=k, name=a["path"], sha256=digest))
        print(group, i, np.mean(means, 0).round(2), flush=True)
        del table
    assert len({(r["group"],r["name"]) for r in rows}) == 2400
    assert len({hashlib.sha256(im).digest() for im in images[:,0]}) == 2400
    print("distinct reference images", len({hashlib.sha256(im).digest() for im in images[:,1]}))
    save("synthetic2400", rows, images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["uieb", "synthetic"])
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("UIEB_ROOT", "Dataset/UIEB")))
    args = parser.parse_args()
    if args.source == "uieb":
        uieb(args.root)
    else:
        synthetic()
