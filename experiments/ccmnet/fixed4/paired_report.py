"""Shared four-metric tables for the training archive and later report refreshes."""
from pathlib import Path
from statistics import fmean
import math

from common import TRAIN, SPEC, read, rows
from nr_quality import KEYS

FR = ('PSNR', 'SSIM', 'LPIPS', 'MSE_255')
LABELS = ('PSNR (dB) ↑', 'SSIM ↑', 'LPIPS ↓', 'MSE_255 ↓')
NOTE = ('MSE_255 is the mean squared RGB error on the 0–255 scale, before PNG rounding. '
        'Lower is better. Each image is scored separately and the scores are averaged.')


def cells(record):
    return [format(float(record[k]), f'.{digits}f') if record.get(k) not in (None,'') else '—'
            for k,digits in zip(FR,(5,5,5,2))]


def grid(header, data):
    return ['| '+' | '.join(map(str,row))+' |'
            for row in [header, ['---']+['---:']*(len(header)-1), *data]]


def overview(results, summary):
    lines = ['# CCM-Net under the LAUD-UIE independent training protocol','',
             'Four independent runs exclude LSUI. WA denotes the historical fixed4 control.',
             'The archive includes selected EMA weights, training and validation histories, per-image scores,',
             'paired confidence intervals, configuration and checkpoint digests.',
             'See experiments/ccmnet/fixed4/README.md for the protocol and loading instructions.','',
             NOTE,'','## Validation at the selected epoch','']
    val = []
    for d in TRAIN:
        selected = results[d]['selection']
        val.append([d,selected['epoch'],*cells(selected['val'])])
    lines += grid(['Source','Selected epoch',*LABELS],val)
    tests = []
    for r in summary:
        extras = [f'{float(r[k]):.5f}' if r.get(k) not in (None,'') else '—' for k in KEYS]
        tests.append([r['test'],r['model'],r['n'],*cells(r),*extras])
    lines += ['', '## Test results', '']
    return lines + grid(['Test','Model','N',*LABELS,'UIQM ↑','UCIQE ↑','NIQE ↓','MUSIQ ↑','Entropy ↑'],tests)


def comparison(results, per, summary):
    """Validate the stored image scores and compare with the original G5 A100 summaries."""
    proto = read(Path('weights/g5_bahvi_full/protocol.json'))
    assert proto['model']=='G5_BA-HVI+Full-Lab'
    records = []
    for d in TRAIN:
        ids = [r['id'] for r in rows(d,'test')]
        g = proto['domains'][d]
        ev = results[d]['evaluation']
        assert g['splits']==SPEC[d]['splits']
        assert ev['results'][d]['manifest_sha256']==g['splits']['test']
        for tag, label in [('G5','G5 (A100)'),('CCM','CCM-Net'),('WA','WA (fixed4)')]:
            if tag == 'G5':
                epoch, scores = g['selected_epoch'], g['test_metrics']
            else:
                epoch = ev['epoch' if tag=='CCM' else 'wa_epoch']
                scores = ev['results'][d][tag]
                img = [r for r in per if r['test']==d and r['model']==tag]
                assert [r['id'] for r in img]==ids
                assert all(math.isclose(float(r['MSE_255']),float(r['MSE_01'])*255**2,
                                        rel_tol=2e-6,abs_tol=1e-8) for r in img)
                line, = [r for r in summary if r['test']==d and r['model']==tag]
                assert int(line['n'])==len(ids)
                for k in FR:
                    avg = fmean(float(r[k]) for r in img)
                    assert math.isclose(scores[k],avg,abs_tol=1e-10)
                    assert math.isclose(float(line[k]),avg,abs_tol=1e-10)
            assert math.isclose(scores['MSE_255'],scores['MSE_01']*255**2,rel_tol=2e-6)
            records.append(dict(test=d,n=len(ids),model=label,epoch=epoch,
                                **{k:scores[k] for k in FR}))
    for mode in ('macro','image_weighted'):
        for label in ('G5 (A100)','CCM-Net','WA (fixed4)'):
            part = [r for r in records if r['test'] in TRAIN and r['model']==label]
            w = [r['n'] if mode=='image_weighted' else 1 for r in part]
            mean = {k:math.fsum(r[k]*weight for r,weight in zip(part,w))/sum(w) for k in FR}
            records.append(dict(test=mode,n=sum(r['n'] for r in part),model=label,epoch='',**mean))
    header = ['Test','Images','Model','Epoch',*LABELS]
    lines = grid(header,[[r['test'],r['n'],r['model'],r['epoch'] or '—',*cells(r)] for r in records])
    lines += ['',NOTE,'','The macro row gives each of the four datasets equal weight. '
              'The image_weighted row gives each of the 983 test pairs equal weight. '
              'Both retain all 555 EUVP-d entries. [Full precision CSV](paired_comparison.csv).']
    return records, '\n'.join(lines)
