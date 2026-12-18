"""Re-evaluate the frozen models on the three no-reference sets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from importlib.metadata import version
import io
import hashlib
import time
from zipfile import ZipFile

from common import REPORT, SPEC, WORK, read, save, sha
from prepare import verify
from test_domain import inputs, control, underwater
from model import CCMNet
from model_v3 import build_v3_model
from nr_quality import FILES, NRQuality, KEYS
import torch

CACHE = WORK / 'nr5'
SETS = ('C60', 'U45', 'EUVP')
EXTRA = {'G5': 'g5_bahvi_full', 'v30_A100': 'v30_a100', 'R3': 'r3_ba2hvi_lca'}
MODELS = ('Input', 'CCM', 'G5', 'WA', 'v30_A100', 'R3')


def frozen(tag, source):
    if tag == 'Input':
        return torch.nn.Identity(), None, None
    if tag == 'WA':
        return control(source), SPEC[source]['epoch'], SPEC[source]['sha256']
    if tag == 'CCM':
        meta = read(REPORT/'results.json')[source]['selection']
        with ZipFile(REPORT/'CCM-Net-LAUD-fixed4.zip') as archive:
            buf = archive.read(f'weights/{source}.pt')
        digest = hashlib.sha256(buf).hexdigest()
        assert digest == meta['sha256']
        epoch = meta['epoch']
        pt = io.BytesIO(buf)
    else:
        wd = Path('weights')/EXTRA[tag]
        meta = read(wd/'protocol.json')['domains'][source]
        pt = wd/meta['file']
        digest = sha(pt)
        assert digest == meta['sha256'] and meta['splits'] == SPEC[source]['splits']
        epoch = meta['selected_epoch']
    state = torch.load(pt, map_location='cpu', weights_only=True)
    assert state['domain'] == source and state['epoch'] == epoch
    net = CCMNet() if tag == 'CCM' else build_v3_model(state['model_config'])
    net.load_state_dict(state['weights'], strict=True)
    return net, epoch, digest


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    quality = NRQuality()
    env = {n: version(n) for n in ['torch', 'torchvision', 'pyiqa', 'numpy', 'scipy', 'scikit-image', 'pillow']}
    config = dict(versions=env, device=torch.cuda.get_device_name(),
                  metric_files=FILES, precision='FP32', batch_size=1, size=256, metrics=KEYS)
    if (CACHE/'config.json').exists():
        import json
        if read(CACHE/'config.json') != json.loads(json.dumps(config)):
            raise RuntimeError('Existing NR scores use a different configuration. Use a fresh cache.')
    else:
        save(CACHE/'config.json', config)
    for name in SETS:
        source = SPEC[name]['source']
        with ThreadPoolExecutor(4) as pool:
            audit = verify(name, 'test', pool)
        images = [(uid, x) for uid, x, _ in inputs(name)]
        assert [r['id'] for r in audit] == [uid for uid, x in images]
        for tag in MODELS:
            start = time.monotonic()
            net, epoch, digest = frozen(tag, source)
            net = net.eval().requires_grad_(False).cuda()
            path = CACHE/name/(tag+'.json')
            meta = dict(test=name, model=tag, epoch=epoch, sha256=digest,
                        manifest_sha256=SPEC[name]['splits']['test'])
            if path.exists():
                prev = read(path)
                assert prev['metadata'] == meta and len(prev['rows']) == len(images)
                continue
            rows = []
            for uid, x in images:
                pred = net(x.cuda()).float().clamp(0, 1)
                if not torch.isfinite(pred).all():
                    raise FloatingPointError(uid)
                scores = quality(pred, lambda rgb: underwater(rgb, True))
                rows.append(dict(id=uid, **scores))
                if len(rows) % 100 == 0:
                    print(name, tag, len(rows), flush=True)
            save(path, dict(metadata=meta, rows=rows))
            print('COMPLETE', name, tag, len(rows), round(time.monotonic()-start, 1),
                  {k:round(sum(r[k] for r in rows)/len(rows),5) for k in KEYS}, flush=True)
            del net


if __name__ == '__main__':
    main()
