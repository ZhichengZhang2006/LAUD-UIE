"""Refresh the released archive from frozen-checkpoint NR scores. Keep all paired tests."""
import csv
import hashlib
import math
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from common import REPORT, SPEC, read, save, sha, rows
from eval_nr5 import CACHE, SETS, MODELS, frozen
from nr_quality import KEYS
from package import ZIP, compare
import numpy as np

LABEL = {'CCM':'CCM-Net','G5':'G5','WA':'WA (fixed4)','Input':'Input','v30_A100':'v3.0 (A100 weights)','R3':'R3'}
HEAD = 'UIQM ↑ | UCIQE ↑ | NIQE ↓ | MUSIQ ↑ | Entropy ↑'


def load_csv(name):
    with (REPORT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    fields = list(dict.fromkeys(k for r in data for k in r))
    if 'Entropy' in fields:
        fields = [k for k in fields if k not in KEYS and not k.startswith('input_')] + list(KEYS)
        fields += ['input_'+k for k in KEYS if 'input_'+k in data[0] or any('input_'+k in r for r in data)]
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def read_scores():
    cfg = read(CACHE/'config.json')
    assert cfg['metrics'] == list(KEYS)
    data, means, provenance = {}, {}, []
    for name in SETS:
        src = SPEC[name]['source']
        ids = [r['id'] for r in rows(name,'test')]
        for tag in MODELS:
            rec = read(CACHE/name/(tag+'.json'))
            doc = rec['metadata']
            _, epoch, digest = frozen(tag, src)
            assert doc == dict(test=name,model=tag,epoch=epoch,sha256=digest,
                               manifest_sha256=SPEC[name]['splits']['test'])
            assert [r['id'] for r in rec['rows']] == ids
            assert all(set(r)=={'id', *KEYS} and all(math.isfinite(r[m]) for m in KEYS) for r in rec['rows'])
            data[name,tag] = rec['rows']
            means[name,tag] = dict(test=name,model=tag,n=len(ids),source=src if epoch else '',epoch=epoch,
                                   **{k:float(np.mean([r[k] for r in rec['rows']])) for k in KEYS})
            provenance.append(doc)
    return data, means, dict(config=cfg, inputs=provenance)


def display(r):
    return ' | '.join(format(float(r[k]),'.5f') if r.get(k) not in ('',None) else '—' for k in KEYS)


def md_table(means, tags):
    lines = ['| Test | Images | Model | Source | Epoch | '+HEAD+' |',
             '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for (name,tag),r in means.items():
        if tag in tags:
            lines.append(f"| {name} | {r['n']} | {LABEL[tag]} | {r['source'] or '—'} | {r['epoch'] or '—'} | {display(r)} |")
    return '\n'.join(lines)+'\n'


def refresh(dest):
    data, means, meta = read_scores()
    nrd = dest/'nr5'
    nrd.mkdir()
    save(nrd/'protocol.json',meta)
    flat = [dict(test=name,model=tag,**r) for (name,tag),items in data.items() for r in items]
    assert len(flat)==2610 and len(means)==18
    write_csv(nrd/'per_image.csv',flat)
    write_csv(nrd/'summary.csv',list(means.values()))
    changes = []
    for tag in MODELS:
        a = [means[n,tag] for n in SETS]
        for mode in ('macro','image_weighted'):
            weights = None if mode=='macro' else [r['n'] for r in a]
            changes.append(dict(average=mode, model=tag, n=435,
                **{m:float(np.average([r[m] for r in a],weights=weights)) for m in KEYS}))
    write_csv(nrd/'averages.csv',changes)
    paired = []
    for name in SETS:
        delta = np.array([[g[k]-c[k] for k in KEYS] for g,c in
                          zip(data[name,'G5'], data[name,'CCM'])])
        rng = np.random.default_rng(42)
        boot = np.concatenate([delta[rng.integers(0,len(delta),(100,len(delta)))].mean(1)
                               for _ in range(100)])
        lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
        for i,k in enumerate(KEYS):
            paired.append(dict(test=name,metric=k,G5_minus_CCM=delta[:,i].mean(),
                               lower95=lo[i],upper95=hi[i]))
    write_csv(nrd/'G5_minus_CCM.csv',paired)
    results = read(REPORT/'results.json')
    per = load_csv('per_image.csv')
    summary = load_csv('summary.csv')
    ci = [r for r in load_csv('paired_bootstrap.csv') if r['test'] not in SETS]
    for name in SETS:
        src = SPEC[name]['source']
        ev = results[src]['evaluation']
        ev['nr_metric_files'] = meta['config']['metric_files']
        old = ev['results'][name]
        pair = {}
        for tag in ('CCM','WA'):
            pair[tag] = [dict(r,**{'input_'+k:b[k] for k in KEYS})
                         for r,b in zip(data[name,tag], data[name,'Input'])]
            records = [r for r in per if r['test']==name and r['model']==tag]
            assert len(records)==len(pair[tag])==old['n']
            for r,new in zip(records,pair[tag]):
                assert r['id']==new['id']
                r.update(new)
            new_metrics = {k:float(np.mean([r[k] for r in pair[tag]])) for k in pair[tag][0] if k!='id'}
            for k in ('UIQM','UCIQE','Entropy'):
                assert abs(new_metrics[k]-old[tag][k])<1e-5, (name,tag,k)
            old[tag] = new_metrics
            line, = [r for r in summary if r['test']==name and r['model']==tag]
            line.update(new_metrics)
        compare(name, src, pair, [], ci)
    save(dest/'results.json',results)
    write_csv(dest/'per_image.csv',per)
    write_csv(dest/'summary.csv',summary)
    write_csv(dest/'paired_bootstrap.csv',ci)
    for f in ('train.csv','validation.csv'):
        shutil.copyfile(REPORT/f,dest/f)
    old = (REPORT/'G5_comparison.md').read_text(encoding='utf8')
    fr = old[old.index('| Test | Images | Model | Source | Epoch | PSNR'):].split('\n\n')[0]
    intro = """# CCM-Net and the G5 main model

## Paired tests

G5 paired scores are from the [A100 archive](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/40fabe91833d89cc02adb34dc80d82202c81e060/reports/hvi_study_20261216).
CCM-Net and historical WA (fixed4) used the local RTX 4060 Laptop GPU. LSUI was excluded.

"""
    note = """## No-reference tests · 2026-12-18

All five metrics were recomputed locally for all methods on the same RTX 4060 Laptop GPU.
G5 uses the frozen BA-HVI+Full-Lab weights. Small changes from the original A100 scores are retained.
Lower NIQE is better. Each column is averaged over images separately. See the [full comparison and protocol](nr5/README.md).

"""
    (dest/'G5_comparison.md').write_text(intro+fr+'\n\n'+note+md_table(means,['CCM','G5','WA']),encoding='utf8',newline='\n')
    old = (REPORT/'README.md').read_text(encoding='utf8')
    lines = [old.split('| Test | Model | N |')[0].rstrip(), '',
             '| Test | Model | N | PSNR (dB) | SSIM | LPIPS | '+HEAD+' |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        cells = [r['test'],r['model'],r['n']]+[format(float(r[k]),'.5f') if r[k] else '—' for k in ('PSNR','SSIM','LPIPS')]
        lines.append('| '+' | '.join(cells)+' | '+display(r)+' |')
    lines += ['', 'The EUVP-d-unique sensitivity check uses 554 distinct input/target file pairs. The primary test uses 555.',
              'Paired bootstrap intervals compare CCM-Net with historical WA (fixed4) and reflect image sampling for one seed.',
              'The five-metric protocol applies to C60, U45 and EUVP. EUVP-s and EUVP-d retain their original paired tests.',
              '', note, '[G5 versus CCM-Net](G5_comparison.md) · [All methods](nr5/summary.csv) · [Image scores](nr5/per_image.csv)','']
    (dest/'README.md').write_text('\n'.join(lines),encoding='utf8',newline='\n')
    text = """# 无参考测试 · 2026-12-18

本次在同一台 RTX 4060 Laptop 上用冻结权重复测 435 张图像。G5 是主模型，WA 为历史 fixed4，v30_A100 和 R3 为额外对照。Input 是原始输入。C60 和 U45 使用 UIEB 权重，EUVP 使用 EUVP-s 权重。

"""
    text += md_table(means,MODELS)
    text += """
## 计分方法

- [G5 减 CCM-Net 的配对差值](G5_minus_CCM.csv)按测试集逐图配对，种子 42，重采样 10,000 次，取 95% 百分位区间。区间只反映图像抽样变化，不含多次训练的波动。NIQE 差值为负时 G5 得分更好。
- 按项目清单读取 RGB 全图，用 Pillow 双线性缩放到 256×256。增强模型使用 FP32 单图推理，输出裁剪至 [0,1]，在保存 PNG 前计分。每项分别逐图取算术均值。
- UIQM、UCIQE 沿用项目实现。Entropy 以 8 位亮度直方图计算 Shannon 熵，单位为 bit。熵增加也可能来自噪声。
- 使用 [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) 0.1.17 的 niqe 和 musiq。NIQE 越低越好，使用默认亮度通道和 96×96 完整块。在 256×256 下，首尺度有效区域为左上 192×192，共四块。MUSIQ 越高越好，使用 KonIQ-10k 权重。不要将不同分辨率或不同权重的分数直接混用。
- [汇总](summary.csv)包含每组结果。[逐图记录](per_image.csv)包含原图及五个模型的 2,610 行得分。[均值](averages.csv)区分三个数据集等权和 435 张图等权。[运行环境和哈希](protocol.json)记录指标权重、模型权重、测试清单及运行版本。
"""
    (nrd/'README.md').write_text(text,encoding='utf8',newline='\n')
    entries = {p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*') if p.is_file()}
    with ZipFile(REPORT/ZIP) as oldzip:
        for d in results:
            key = 'weights/'+d+'.pt'
            entries[key] = oldzip.read(key)
            assert hashlib.sha256(entries[key]).hexdigest()==results[d]['selection']['sha256']
    assert len(results)==4
    checks = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n,b in sorted(entries.items()))
    with ZipFile(dest/ZIP,'w',ZIP_DEFLATED) as z:
        for name,b in sorted(entries.items()):
            z.writestr(name,b)
        z.writestr('SHA256SUMS',checks)
    with ZipFile(dest/ZIP) as z:
        assert z.testzip() is None and all(z.read(k)==v for k,v in entries.items())
    (dest/'SHA256SUMS').write_text(sha(dest/ZIP)+'  '+ZIP+'\n',encoding='ascii',newline='\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    with tempfile.TemporaryDirectory(dir=REPORT.parent) as folder:
        staging = Path(folder)
        refresh(staging)
        for f in staging.rglob('*'):
            if f.is_file():
                target = REPORT/f.relative_to(staging)
                target.parent.mkdir(parents=True,exist_ok=True)
                f.replace(target)
    print('Verified',sha(REPORT/ZIP))
