"""Audit independent evaluations, compare paired images, export all results."""
from run_ablation import *
import numpy as np
import csv

report=Path("reports/ablation_v30/no_tv")
order=["WA-Base","WA+Attn","WA+Attn+HVIWave","WA-Full",*masks]
metrics=["PSNR","SSIM","LPIPS","HF","LL"]
digits=[4,5,5,7,7]
base=root/"UIEB/WA-Full"
old=root/"loss_study/no-tv"
def write_table(lines,data):
    lines+=["| 模型 | 轮次 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | 高频 MAE ↓ | 低频 MAE ↓ |",
            "|:--|--:|--:|--:|--:|--:|--:|"]
    for a,r in data.items():
        lines.append(f"| {a} | {r['epoch']} | "+" | ".join(f"{r['means'][k]:.{n}f}" for k,n in zip(metrics,digits))+" |")
    lines.append("")

def paired(arr,bootstrap):
    ci=np.quantile(arr[bootstrap].mean(axis=1),[.025,.975])
    return dict(mean=float(arr.mean()),ci=ci.tolist(),higher=int((arr>0).sum()),lower=int((arr<0).sum()))

def score(r):
    m=r["val"]
    return (m["PSNR"]+40*m["SSIM"]-15*m["LPIPS"],m["PSNR"],-r["epoch"])

def main():
    result={}
    diag=dest/"diagnostics"
    ref_ids=[r["id"] for r in read(base/"eval/per_image.json")]
    assert len(set(ref_ids))==89
    bs=np.random.default_rng(42).integers(0,89,(20000,89))
    report.mkdir(parents=True,exist_ok=True)
    def matrix(rows):
        assert [r["id"] for r in rows]==ref_ids
        return np.array([[r[k] for k in metrics[:3]] for r in rows])
    for a in arms:
        d=dest/"UIEB"/a
        verify(a,d)
        hist=read(d/"val_history.json")[3:]
        peak=max(r["val"]["PSNR"] for r in hist)
        sel=max((r for r in hist if r["val"]["PSNR"]>=peak-.15),key=score)
        assert sel["epoch"]==read(d/"summary.json")["selected_epoch"]
        assert all("tv_l" not in h and np.isfinite(h["loss"]) for h in read(d/"train_history.json"))
        assert read(d/"eval/summary.json")["manifest_sha256"]==read(base/"config.json")["manifest_sha256"]["test"]
    logs=[]
    for mode in ("selected","epoch60","frozen"):
        raw=read(diag/(mode+".json"))
        frozen=mode=="frozen"
        baseline="Full" if frozen else "WA-Full"
        entries=read(diag/"protocol.json")["probes"] if frozen else order
        assert set(raw)==set(entries)
        arrays={}
        result[mode]={}
        for a in entries:
            d=dest/"UIEB"/("WA-Full" if frozen else a)
            r=raw[a]
            assert r["sha256"]==sha(d/("best.pt" if mode=="selected" else "candidates/epoch_0060.pt"))
            assert r["epoch"]==(read(d/"summary.json")["selected_epoch"] if mode=="selected" else 60)
            x=np.column_stack([matrix(r["rows"]),[[v["HF"],v["LL"]] for v in r["rows"]]])
            assert np.isfinite(x).all()
            if mode=="selected":
                y=matrix(read(d/"eval/per_image.json"))
                np.testing.assert_allclose(x[:,:3],y,rtol=1e-5,atol=1e-5)
                x[:,:3]=y
                np.testing.assert_allclose(y.mean(0),[read(d/"eval/summary.json")["metrics"][k] for k in metrics[:3]],atol=1e-9)
            arrays[a]=x
            result[mode][a]=dict(epoch=r["epoch"],means=dict(zip(metrics,x.mean(0).tolist())))
            logs.extend([[mode,a,r["epoch"],name,*row] for name,row in zip(ref_ids,x)])
        if mode=="epoch60":
            ref60=arrays[baseline]
        if frozen:
            np.testing.assert_allclose(ref60,arrays[baseline],atol=1e-7)
        for a in entries:
            if a==baseline:continue
            diff=arrays[a]-arrays[baseline]
            result[mode][a]["delta"]={k:paired(arr,bs) for k,arr in zip(metrics,diff.T)}
    result["tv"]={}
    control=matrix(read(base/"eval/per_image.json"))
    for a,d in [("原八项",base),("上次去 TV",old),("本次去 TV",dest/"UIEB/WA-Full")]:
        x=matrix(read(d/"eval/per_image.json"))
        result["tv"][a]=dict(epoch=read(d/"eval/summary.json")["selected_epoch"],means=dict(zip(metrics,x.mean(0).tolist())),
                               delta={k:paired(arr,bs) for k,arr in zip(metrics,(x-control).T)})
    save(report/"results.json",result)
    with (report/"逐图结果.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["mode","model","epoch","id",*metrics])
        w.writerows(logs)
    lines=["# WaveAxial-UIE v3.0 去 TV 后的消融实验","",
           "UIEB 训练、验证、测试分别为 712、89 和 89 对图像。8 组模型分别从头训练 150 轮，种子 42，微批 4，累积 2 批。评测采用 256 × 256、FP32 单张推理。原八项和前次七项仅用于历史对照。","",
           "## 只移除 TV 的结果","",
           "| 配置 | 轮次 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |","|:--|--:|--:|--:|--:|"]
    for a,r in result["tv"].items():
        m=r["means"]
        lines.append(f"| {a} | {r['epoch']} | {m['PSNR']:.4f} | {m['SSIM']:.5f} | {m['LPIPS']:.5f} |")
    lines+=["","两次去 TV 采用同一随机种子，属于同一设置的重跑。训练过程存在数值波动。以下所有差值均以本次训练的七项完整模型为基准。","",
            "## 统一七项损失的网络消融","",
            "原八项中仅取消 0.0005 × TV。像素、结构、频谱和颜色损失均在裁剪后计算，越界约束作用于裁剪前输出。感知项从第 20 轮开始引入，在第 39 轮达到目标权重。","",
            "L = Charbonnier + 0.15 MSE + 0.25 (1 − SSIM) + 0.05 FFT + 0.02 Lab + 0.025 wₑ LPIPS + 0.01 Range","",
            "旧版前三组使用简化监督，本次将其也统一为七项。因此旧表与新表前三组的差异无法单独归因于 TV。WA+Attn+HVIWave 同时引入颜色编码和小波跳连。NoHF、NoFiLM、NoPolar 和 NoCross 分别屏蔽高频子带、低频调制、极坐标通道和跨通道混合。",""]
    for mode,title in [('selected','验证集独立选模'),('epoch60','同一训练轮次'),('frozen','固定第 60 轮完整模型权重')]:
        lines+=["## "+title,""]
        if mode=="selected":
            lines+=["从第 40 轮起，在验证集 PSNR 距峰值不超过 0.15 dB 的候选中，选择 PSNR + 40 × SSIM − 15 × LPIPS 最高的 EMA 权重。每 10 轮验证一次。",""]
        if mode=="epoch60":
            lines+=["所有模型均取第 60 轮候选权重，再次比较以判断排名是否依赖选模。",""]
        if mode=="frozen":
            lines+=["此表在同一份第 60 轮完整模型权重上逐项屏蔽信号，共 15 项干预，另含不屏蔽信号的 Full 对照。固定权重的变化只反映已有参数的依赖。",""]
        write_table(lines,result[mode])
    for mode,title in [('tv','两次七项减原八项'),('selected','选中轮变体减本次七项完整模型'),('epoch60','第 60 轮变体减同轮七项完整模型')]:
        lines+=["## "+title,"","| 配置 | ΔPSNR (dB) | ΔSSIM | ΔLPIPS |","|:--|--:|--:|--:|"]
        for a,r in result[mode].items():
            if a in ("WA-Full","原八项"):continue
            row=[]
            for k,p in zip(metrics[:3],digits):
                u=r["delta"][k]
                row.append(f"{u['mean']:+.{p}f} [{u['ci'][0]:+.{p}f}, {u['ci'][1]:+.{p}f}]")
            lines.append("| "+a+" | "+" | ".join(row)+" |")
        lines+=[""]
    lines+=["差值区间按图像编号配对，重采样 20,000 次，取 2.5% 和 97.5% 分位数。区间只反映 89 张图像的抽样波动，未校正多重比较，不能代表不同训练种子的波动。高频与低频 MAE 在量化前按一级正交 Haar 系数计算。","",
            "[所有逐图结果](逐图结果.csv)　[完整统计](results.json)　[本地训练结果](../../../runs_v3/ablation_v30/no_tv/UIEB/)"]
    (report/"七项损失消融报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:42]))
if __name__=="__main__":
    main()
