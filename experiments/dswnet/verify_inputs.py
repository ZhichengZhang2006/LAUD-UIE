"""Audit cross-split file identity before any test inference."""
from cache import SPEC, TRAIN, check
from audit import NR
for src in TRAIN:
    known = {r[k] for split in ('train','val') for r in check(src,split) for k in ('input','target')}
    for d in [src]+sorted(k for k in NR if SPEC[k]['source']==src):
        items = check(d,'test')
        matches = [r['id'] for r in items if any(r.get(k) in known for k in ('input','target'))]
        print(src,d,len(items),len(matches),matches[:5])
        assert not matches
