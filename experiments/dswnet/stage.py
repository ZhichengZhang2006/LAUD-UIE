"""Stage official DSW-Net and local LAUD modules for the isolated server run."""
import json
import sys
import tarfile
from pathlib import Path

from prepare import build

root = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
dest = root/'tmp/dsw_five'
build(Path(sys.argv[1]), dest)


def read(p):
    return json.loads(p.read_bytes())


ref = root/'reports/fixed4_v30'
weights = read(root/'weights/fixed4/protocol.json')
spec = {}
for d in ['UIEB','UFO-120','EUVP-s','EUVP-d','LSUI']:
    cfg = read(ref/'training'/d/'config.json')
    spec[d] = {k:cfg[k] for k in ('domain','epochs','batch_size','grad_accum','lr','weight_decay',
                                  'eval_every','seed','counts','manifest_sha256')}
    spec[d].update(wa_sha256=weights[d]['sha256'], wa_epoch=weights[d]['epoch'])
for d in ('U45','C60','EUVP'):
    prev = read(ref/'nr'/d/'summary.json')
    spec[d] = dict(source=prev['source_domain'],n=prev['n'],manifest_sha256=prev['manifest_sha256'])
(dest/'protocol.json').write_bytes(json.dumps(spec,indent=2).encode())
files = ['protocol.json','sfw.py','ssim_loss.py']
src = root/'laud_v3'
sources = [src/(k+'_v3.py') for k in ('train','model','adaptive','data','losses','metrics','underwater_metrics')]
sources += [here.parent/'ccmnet/laud_protocol'/p for p in ['audit.py','suite.py']]
sources.append(src/'nr_quality.py')
sources += [here/name for name in ['train.py','fourier.py','check_fft.py','env.sh','run.sh','benchmark.py','smoke_eval.py','cache.py','verify_inputs.py']]
for path in sources:
    data = path.read_bytes()
    if path.name=='suite.py':
        # Only the common I/O and quality functions. Do not add a parent to sys.path.
        s = data.decode('utf8')
        data = (s[:s.index('sys.path.insert(')] + s[s.index('def save('):s.index('def load(')]).encode()
    (dest/path.name).write_bytes(data.replace(b'\r\n', b'\n') if path.suffix=='.sh' else data)
    files.append(path.name)
with tarfile.open(root/'tmp/dsw_five.tar','w') as archive:
    for name in files:
        archive.add(dest/name, arcname=name)
