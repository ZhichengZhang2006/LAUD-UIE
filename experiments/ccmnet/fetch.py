"""Fetch a subset of UWCNN parquet shards and verify their LFS SHA-256."""
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from prepare import SHARDS as selected

ROOT = "https://hf-mirror.com/datasets/zkawfanx/UWCNN"
REV = "baea38b3149d98253b1bac903abc0f0943f554c6"
SHARDS = Path("shards")
SHARDS.mkdir(exist_ok=True)
if not Path("files.json").exists():
    subprocess.run(["curl", "-fsSL", f"https://hf-mirror.com/api/datasets/zkawfanx/UWCNN/tree/{REV}/data",
                    "-o", "files.json"], check=True)
files = sorted(json.loads(Path("files.json").read_text()), key=lambda r:r["path"])
assert len(files) == 50
chunk = 32*1024**2


def fetch(job):
    i,start = job
    row = files[i]
    dest = SHARDS / f"{i:02}.parquet"
    part = SHARDS / f"{i:02}.{start}"
    n = min(chunk, row["size"]-start)
    for attempt in range(30):
        if dest.exists() or (part.exists() and part.stat().st_size == n):
            return
        tmp = Path(str(part)+".partial")
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset == n:
            tmp.rename(part)
            return
        segment = Path(str(part)+".next")
        segment.unlink(missing_ok=True)
        code = subprocess.call(["curl", "-fsSL", "--max-time", "40", "--connect-timeout",
                                "8", "-Y", "200000", "-y", "8", "-r",
                                f"{start+offset}-{start+n-1}", "-o", str(part)+".next",
                                f"{ROOT}/resolve/main/{row['path']}"])
        if segment.exists() and segment.stat().st_size <= n-offset:
            with tmp.open("ab") as f:
                f.write(segment.read_bytes())
            segment.unlink()
        if not code and tmp.stat().st_size == n:
            tmp.rename(part)
            return
        time.sleep(1)
    raise IOError(part)


with ThreadPoolExecutor(16) as pool:
    tasks = {i: [pool.submit(fetch,(i,k)) for k in range(0,files[i]["size"],chunk)]
             for i in selected}
    for i in selected:
        dest = SHARDS / f"{i:02}.parquet"
        offsets = list(range(0,files[i]["size"],chunk))
        if not dest.exists():
            for job in tasks[i]:
                job.result()
            with dest.with_suffix(".tmp").open("wb") as out:
                for k in offsets:
                    out.write((SHARDS / f"{i:02}.{k}").read_bytes())
            assert hashlib.sha256(dest.with_suffix(".tmp").read_bytes()).hexdigest() == files[i]["lfs"]["oid"]
            dest.with_suffix(".tmp").rename(dest)
            for k in offsets:
                (SHARDS / f"{i:02}.{k}").unlink()
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == files[i]["lfs"]["oid"]
        print(i, "verified", time.ctime(), flush=True)
