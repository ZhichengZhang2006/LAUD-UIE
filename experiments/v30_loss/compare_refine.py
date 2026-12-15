"""Validate selected checkpoints and compare all loss variants. Run from project root."""
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from refine import folder, variants, select

root = folder.parent
old = root/'loss_study'
base = root/'UIEB/WA-Full'
paths={'original':base, 'no-tv':old/'no-tv', 'compact':old/'compact',
       **{k:folder/k for k in variants}}
out = Path('reports/ablation_v30/loss_refine')
keys=('PSNR','SSIM','LPIPS','detail','tv','outside_pct','overshoot')
header='PSNR ↑ | SSIM ↑ | LPIPS ↓ | 高频 MAE ↓ | 参数场 TV | 越界率 (%) | 越界幅度'
digits=(4,5,5,7,6,4,7)

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def score(m):
    return m['PSNR']+40*m['SSIM']-15*m['LPIPS']

def verify():
    reference=read(base/'config.json')
    vchoice=read(folder/'validation_choice.json')
    reproduction=select({a:read(paths[a]/'summary.json')['val'] for a in variants},read(base/'summary.json')['val'])
    assert all(vchoice[k]==v for k,v in reproduction.items())
    for a in variants:
        d=paths[a]
        cfg=read(d/'config.json')
        assert all(cfg[k]==v for k,v in reference.items() if k not in ('efficiency','loss_config'))
        expected=dict(reference['loss_config'],mse_weight=0.,fft_weight=0.,lab_weight=.02 if a=='trio-lab' else 0.,
                      tv_weight=0.,range_weight=0.,charb_on_raw=False)
        if a=='trio-strong':
            expected.update(ssim_weight=.4,lpips_weight=.04)
        assert cfg['loss_preset']==a and expected==cfg['loss_config']
        tr=read(d/'train_history.json')
        assert [r['epoch'] for r in tr]==list(range(1,151))
        assert all(math.isfinite(r['loss']) for r in tr)
        val=read(d/'val_history.json')
        assert [r['epoch'] for r in val]==list(range(10,151,10))
        peak=max(r['val']['PSNR'] for r in val[3:])
        selected=max((r for r in val[3:] if r['val']['PSNR']>=peak-.15),
                     key=lambda r:(score(r['val']),r['val']['PSNR'],-r['epoch']))
        ev=read(d/'eval/summary.json')
        assert ev['n']==89 and ev['manifest_sha256']==cfg['manifest_sha256']['test']
        assert ev['selected_epoch']==selected['epoch']==read(d/'summary.json')['selected_epoch']
        assert ev['checkpoint_sha256']==sha(d/'best.pt')==sha(d/selected['path'])==vchoice['weights'][a]
        assert len(list((d/'eval/images').glob('*.png')))==89
        for p in d.rglob('*.pt'):
            with zipfile.ZipFile(p) as f:
                assert f.testzip() is None
    return vchoice

def main():
    choice=verify()
    ref_ids=[r['id'] for r in read(base/'eval/per_image.json')]
    assert len(set(ref_ids))==89
    old_fields=read(Path(__file__).with_name('fields.json'))
    diagnostic=read(folder/'diagnostics.json')
    diagnostic.update({k:old_fields[k] for k in ('compact','no-tv')})
    boot=np.random.default_rng(42).integers(0,89,(20000,89))
    result={'choice':choice,'validation':{},'selected':{},'epoch60':{}}
    lines=['# UIEB 损失精简复评','', '## 验证集选择','',
           '| 配置 | 轮次 | PSNR (dB) | SSIM | LPIPS | 综合分 |','|:--|--:|--:|--:|--:|--:|']
    for a,d in paths.items():
        s=read(d/'summary.json')
        v=s['val']
        result['validation'][a]=dict(epoch=s['selected_epoch'],score=score(v),**v)
        lines.append(f"| {a} | {s['selected_epoch']} | {v['PSNR']:.4f} | {v['SSIM']:.5f} | {v['LPIPS']:.5f} | {score(v):.4f} |")
    lines+=['',f"本次新增三组中，通过验证集筛查的有 {', '.join(choice['qualified']) or '0 组'}。验证排名首位为 {choice['leader']}。综合分 = PSNR + 40 × SSIM − 15 × LPIPS。各组先在本组 PSNR 峰值下方 0.15 dB 内选轮，再按预设范围和综合分筛选新方案。详见 [实验设计](../../../experiments/v30_loss/EXPERIMENT_LOG.md)。",""]
    for mode,title in [('selected','独立选模'),('epoch60','统一第 60 轮')]:
        lines+=['## 测试集 · '+title,'','| 配置 | 轮次 | '+header+' |','|:--|'+'--:|'*8]
        for a,d in paths.items():
            ev=read(d/'eval/summary.json')
            e=ev['selected_epoch'] if mode=='selected' else 60
            raw=diagnostic[a][str(e)]
            assert sha(d/'candidates'/f'epoch_{e:04d}.pt')==raw['checkpoint_sha256']
            assert [r['id'] for r in raw['rows']]==ref_ids
            values=np.array([[r[k] for k in keys] for r in raw['rows']])
            assert np.isfinite(values).all()
            if mode=='selected':
                pred=read(d/'eval/per_image.json')
                assert [r['id'] for r in pred]==ref_ids
                for j,k in enumerate(keys[:3]):
                    arr=[r[k] for r in pred]
                    np.testing.assert_allclose(values[:,j],arr,rtol=1e-5,atol=1e-5)
                    assert abs(np.mean(arr)-ev['metrics'][k])<1e-8
                    values[:,j]=arr
            rec={'epoch':e, 'means':dict(zip(keys,values.mean(0).tolist())),'sha256':raw['checkpoint_sha256']}
            result[mode][a]=rec
            lines.append(f'| {a} | {e} | '+' | '.join(f'{v:.{p}f}' for v,p in zip(values.mean(0),digits))+' |')
            if a=='original':
                ref=values
                continue
            rec['delta']={}
            for k,diff in zip(keys,(values-ref).T):
                rec['delta'][k]=dict(mean=float(diff.mean()),ci=np.quantile(diff[boot].mean(1),[.025,.975]).tolist(),
                                     higher=int((diff>0).sum()),lower=int((diff<0).sum()))
        lines+=['','相对八项基线的均值差及图像配对 95% 区间。正值表示数值升高。','',
                '| 方案 | ΔPSNR (dB) | ΔSSIM | ΔLPIPS |','|:--|--:|--:|--:|']
        for a in variants:
            row=[]
            for k,p in zip(keys[:3],digits):
                m=result[mode][a]['delta'][k]
                row.append(f"{m['mean']:+.{p}f} [{m['ci'][0]:+.{p}f}, {m['ci'][1]:+.{p}f}]")
            lines.append(f'| {a} | '+' | '.join(row)+' |')
        lines+=['']
    lines+=['## 结果解释','',
            'original 为原八项，no-tv 仅删总变分，compact 为上一版在裁剪前计算像素重建的三项。trio 在裁剪后计算 Charbonnier、1 − SSIM 和 VGG LPIPS，最终权重依次为 1、0.25 和 0.025。trio-strong 将后两项改为 0.4 和 0.04。trio-lab 在 trio 上加 0.02 倍归一化 Lab 距离。三者均取消 MSE、频谱、越界和 TV 损失。感知项第 20 轮开始线性引入，第 39 轮达到全权重。','',
            '使用同一批 89 张图像，以 FP32 单图推理，按图像编号配对重采样 20,000 次。高频 MAE 取量化前一级 Haar 的三个高频子带与参考的平均绝对误差。参数场 TV 在插值前测量，越界率按原始 RGB 分量计，越界幅度为所有分量的平均裁剪量。PSNR 单位为 dB。','',
            '此前已在该测试集上评估过原模型和旧精简方案。本轮先按验证集锁定排名，再复评所有候选。单个随机种子、单域实验，区间仅反映图像抽样变化，不能证明等效。不同候选的测试结果仅用于探索性对照，未用于重选轮次。']
    out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (out/'损失精简对照.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:45]))
if __name__=='__main__':
    main()
