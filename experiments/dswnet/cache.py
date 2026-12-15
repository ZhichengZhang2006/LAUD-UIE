"""Load the same manifests as fixed4 and verify source file digests."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from audit import ROOT, FIXED, DOMAINS, NR, manifest, rows
from data_v3 import ManifestDataset256, sha256

SPEC = json.loads(Path('protocol.json').read_bytes())
TRAIN = [d for d in DOMAINS if d not in NR]


def check(d, split):
    cfg = SPEC[d]
    p = manifest(d).with_name(split+'.csv')
    if d in NR:
        expected, n = cfg['manifest_sha256'], cfg['n']
    else:
        expected, n = cfg['manifest_sha256'][split], cfg['counts'][split]
    assert sha256(p) == expected, p
    ref = ROOT/'images.sha256' if d == 'UIEB' else FIXED/(d+'.sha256')
    if not ref.is_file():
        ref = ROOT/'manifests_v3/hashes'/(d+'.sha256')
    files = {line[66:]:line[:64] for line in ref.read_text().splitlines()}
    records = rows(p)
    assert n == len(records) == len({r['id'] for r in records})
    def verify(r):
        hashes = {}
        for k in ('input','target'):
            if r.get(k):
                hashes[k] = sha256(p.parent/r[k])
                assert hashes[k] == files[r[k].removeprefix('../../')], r
        return dict(id=r['id'], **hashes)
    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(verify,records))


def build(d):
    dest = Path('cache')/d
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'verified.json').exists():
        return
    hashes, seen = {}, set()
    for split in ('train','val','test'):
        audit = check(d, split)
        files = {r[k] for r in audit for k in ('input','target')}
        assert not seen.intersection(files), (d,split)
        seen.update(files)
        if split == 'test':
            continue
        ds = ManifestDataset256(manifest(d).with_name(split+'.csv'),cache_in_ram=False,
                                allow_scaled_pair=d=='UFO-120')
        path = dest/(split+'.npy')
        arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8,shape=(len(ds),2,3,256,256))
        with ThreadPoolExecutor(6) as pool:
            for i,pair in enumerate(pool.map(ds._load_pair_uint8,ds.rows)):
                arr[i] = pair
        del arr
        hashes[split] = sha256(path)
        print(d,split,len(ds),hashes[split])
    tmp = dest/'verified.tmp'
    tmp.write_text(json.dumps(dict(config=SPEC[d], hashes=hashes)))
    tmp.replace(dest/'verified.json')


def dataset(d,split):
    dest = Path('cache')/d
    meta = json.loads((dest/'verified.json').read_bytes())
    path = dest/(split+'.npy')
    assert meta['config'] == SPEC[d] and sha256(path) == meta['hashes'][split]
    ds = ManifestDataset256(manifest(d).with_name(split+'.csv'), augment=split=='train',
                            allow_scaled_pair=d=='UFO-120', seed=42, cache_in_ram=False)
    data = np.load(path)
    ds.inputs,ds.targets = data[:,0],data[:,1]
    assert len(ds) == len(data)
    return ds


if __name__ == '__main__':
    for domain in TRAIN:
        build(domain)
        print('VERIFIED',domain)
