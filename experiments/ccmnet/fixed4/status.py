"""Read-only progress summary. The ETA covers training batches only."""
from common import WORK, TRAIN, SPEC, read
import json
import time


def current():
    state=read(WORK/'state.json')
    stats=dict(state=state,domains={})
    done=total=0
    seconds=batches=0
    for d in TRAIN:
        root=WORK/d
        n=SPEC[d]['counts']['train']//4
        total+=n*SPEC[d]['epochs']
        if not (root/'progress.json').exists():
            continue
        p=read(root/'progress.json')
        done+=n*(p['epoch']-1)+p['batch']
        row=dict(progress=p,age_s=int(time.time()-(root/'progress.json').stat().st_mtime))
        if (root/'train_history.json').exists():
            history=read(root/'train_history.json')
            for r in history[-10:]:
                seconds+=r['sec']
                batches+=r['total']
        if (root/'val_history.json').exists():
            vals=read(root/'val_history.json')
            if vals:
                row['latest_val']=vals[-1]
        if (root/'selection.json').exists():
            row['selected']=read(root/'selection.json')
        if (root/'evaluation.json').exists():
            row['test']=read(root/'evaluation.json')['results']
        elif (root/'eval').exists():
            row['partial_test']={p.parent.name:read(p) for p in (root/'eval').glob('*/summary.json')}
        stats['domains'][d]=row
    stats.update(completed_batches=done,total_batches=total,percent=round(100*done/total,2),
                 remaining_training_hours=round((total-done)*seconds/batches/3600,2) if batches else None)
    if (WORK/'failure.json').exists():
        stats['failure']=read(WORK/'failure.json')
    return stats


if __name__=='__main__':
    print(json.dumps(current(),indent=2))
