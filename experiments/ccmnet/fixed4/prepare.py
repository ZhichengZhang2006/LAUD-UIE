"""Verify all files against the original fixed-four digests, then cache only train/val."""
from concurrent.futures import ThreadPoolExecutor
from common import WORK, TRAIN, SPEC, tests, manifest, rows, sha, save, read
import numpy as np
from data_v3 import ManifestDataset256


def verify(d, split, pool):
    expected={r[66:]:r[:64] for r in open(f'manifests_v3/hashes/{d}.sha256',encoding='utf8').read().splitlines()}
    root=manifest(d,split).parent
    def inspect(r):
        item=dict(id=r['id'])
        for k in ('input','target'):
            if r.get(k):
                item[k]=sha(root/r[k])
                assert item[k]==expected[r[k].removeprefix('../../')],r
        return item
    return list(pool.map(inspect,rows(d,split)))


def prepare(d):
    dest=WORK/"cache"/d
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"verified.json").is_file():
        return
    seen=set()
    cache={}
    with ThreadPoolExecutor(6) as pool:
        for domain,split in [(d,'train'),(d,'val')]+[(name,'test') for name in tests(d)]:
            print('checking',domain,split,flush=True)
            records=verify(domain,split,pool)
            hashes={r[k] for r in records for k in ('input','target') if k in r}
            assert not seen.intersection(hashes),(domain,split,'overlap')
            save(dest/f'{domain}_{split}.json',records)
            if split=='test':
                continue
            seen.update(hashes)
            ds=ManifestDataset256(manifest(d,split),augment=False,cache_in_ram=False,allow_scaled_pair=d=='UFO-120')
            path=dest/(split+'.npy')
            arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(ds),2,3,256,256))
            for i,pair in enumerate(pool.map(ds._load_pair_uint8,ds.rows)):
                arr[i]=pair
            del arr
            cache[split]=sha(path)
    save(dest/'verified.json',dict(domain=d,cache=cache,spec=SPEC[d],test_sets=tests(d)))
    print('verified',d,flush=True)


def dataset(d,split):
    dest=WORK/"cache"/d
    meta=read(dest/"verified.json")
    path=dest/(split+'.npy')
    assert meta['spec']==SPEC[d] and sha(path)==meta['cache'][split]
    ds=ManifestDataset256(manifest(d,split),augment=split=='train',cache_in_ram=False,allow_scaled_pair=d=='UFO-120')
    data=np.load(path)
    assert len(ds)==len(data)
    ds.inputs,ds.targets=data[:,0],data[:,1]
    return ds


if __name__=='__main__':
    for name in TRAIN:
        prepare(name)
    print('ALL VERIFIED')
