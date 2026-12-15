"""Secondary comparison, fixed at the original WA-Full epoch selected before this study."""
from queue_train import *
lock=(STUDY/'matched.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dest=STUDY/'matched'
dest.mkdir(exist_ok=True)
epoch=read(BASE/'UIEB/WA-Full/summary.json')['selected_epoch']
assert epoch==60
for a in TRAIN:
    path=STUDY/'UIEB'/a
    assert (STUDY/(a+'.verified.json')).exists()
    ckpt=path/'candidates'/f'epoch_{epoch:04d}.pt'
    if sha(ckpt)==sha(path/'best.pt'):
        (dest/a).mkdir(exist_ok=True)
        for f in ['summary.json','per_image.json']:
            shutil.copyfile(path/'eval'/f,dest/a/f)
    else:
        subprocess.run([sys.executable,'-B',str(SRC/'eval_v3.py'),'--domain','UIEB','--checkpoint',str(ckpt),
                    '--manifest','manifests_v3/UIEB/test.csv','--output',str(dest/a)],env=ENV,check=True)
    result=read(dest/a/'summary.json')
    assert result['checkpoint_sha256']==sha(ckpt) and result['n']==89 and result['selected_epoch']==60
    print(a,epoch,result['metrics'])
archive(dest)
