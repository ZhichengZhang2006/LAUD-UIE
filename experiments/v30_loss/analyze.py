"""Rebuild the paired UIEB loss study from the project root with Python and NumPy."""
from pathlib import Path
from statistics import median
import hashlib
import json
import numpy as np

here = Path(__file__).resolve().parent
root = Path("runs_v3/ablation_v30")
out = Path("reports/ablation_v30/loss_study")
paths = {"original":root/"UIEB/WA-Full", **{a:root/"loss_study"/a for a in ("no-tv","compact")}}
labels = {"original":"原八项", "no-tv":"去除 TV", "compact":"精简三项"}
metrics = ("PSNR","SSIM","LPIPS","tv","outside_pct","overshoot","detail")
precision = (4,5,5,6,4,7,7)
names = ("PSNR (dB)","SSIM","LPIPS","参数场 TV","越界率 (%)","平均越界幅度","高频 MAE")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

def summarize():
    probe = read(here/"probe.json")
    assert len(set(probe["train_ids"]))==96
    grads = {}
    for e,record in probe["epochs"].items():
        assert len(record)==24
        assert sha(paths["original"]/"candidates"/f"epoch_{int(e):04}.pt")==probe["hashes"][e]
        grads[e] = {k:{m:median(r["terms"][k][m] for r in record) for m in t}
                    for k,t in record[0]["terms"].items()}
    ids=[r["id"] for r in read(paths["original"]/"eval/per_image.json")]
    assert len(set(ids))==89 and not set(ids).intersection(probe["train_ids"])
    fields=read(here/"fields.json")
    boot=np.random.default_rng(42).integers(0,len(ids),(20000,len(ids)))
    results={"gradients":grads,"bootstrap":{"draws":len(boot),"seed":42,"n":len(ids)},"table":[]}
    for mode in ("selected","epoch60"):
        results[mode]={}
        for arm,folder in paths.items():
            ev=read(folder/"eval/summary.json")
            epoch=ev["selected_epoch"] if mode=="selected" else 60
            chunk=fields[arm][str(epoch)]
            digest=sha(folder/"candidates"/f"epoch_{epoch:04}.pt")
            assert digest==chunk["checkpoint_sha256"]
            rows=chunk["rows"]
            assert ids==[r["id"] for r in rows]
            values=np.array([[r[k] for k in metrics] for r in rows])
            assert np.isfinite(values).all()
            if mode=="selected":
                assert digest==ev["checkpoint_sha256"]
                source=read(folder/"eval/per_image.json")
                assert ids==[r["id"] for r in source]
                for j,k in enumerate(metrics[:3]):
                    np.testing.assert_allclose(values[:,j],[r[k] for r in source],atol=1e-5,rtol=1e-5)
                    values[:,j]=[r[k] for r in source]
            stats={"epoch":epoch,"sha256":digest,"means":dict(zip(metrics,values.mean(0).tolist()))}
            if mode=="selected":
                results["table"].append([labels[arm],str(epoch)]+[f"{v:.{p}f}" for v,p in zip(values.mean(0)[:5],precision)])
            if arm=="original":
                ref=values
            else:
                diff=values-ref
                stats["paired"]={}
                for k,d in zip(metrics,diff.T):
                    ci=np.quantile(d[boot].mean(1),[0.025,0.975])
                    stats["paired"][k]={"mean":float(d.mean()),"ci":ci.tolist(),
                                        "lower":int((d<0).sum()),"higher":int((d>0).sum())}
            results[mode][arm]=stats
    return results

def report(s,comments):
    lines=["# WaveAxial-UIE v3.0 损失函数精简与验证","",*comments["analysis"],"",comments["conclusion"],"",
           "## 设计与对照","",
           "三组使用 UIEB 的同一划分（训练 712 对、验证 89 对、测试 89 对），固定种子 42 和 WA-Full 网络，从头训练 150 轮。原八项使用先前完成的消融基线。新增两组在服务器的 HVI 环境中训练。每组都按验证集选择 EMA 权重，另在共同的第 60 轮独立复评。测试为 256 × 256、单张 FP32 前向。","",
           "- 原八项在裁剪输出 ŷ 上计算 Charbonnier、MSE、SSIM 损失、频谱差异、Lab 差异和 LPIPS，另对裁剪前输出 z 的越界幅度及插值前的颜色参数场 Z 施加正则。",
           "- 去除 TV 组只取消 0.0005 × TV(Z)，直接检验该项。",
           "- 精简三项为 Charbonnier(z, y) + 0.25 × (1 − SSIM(ŷ, y)) + 0.025 × wₑ × LPIPS(ŷ, y)。其中 ŷ = clip(z, 0, 1)，Charbonnier 为各元素误差平方加 10⁻⁶ 后开方的均值，wₑ = clip((e − 19)/20, 0, 1)。",
           "- 裁剪前计算像素误差，使过曝或欠曝到越界的分量仍可收到指向参考值的梯度。结构和感知项仍在最终可见图像上计算。这一组同时改变了五项权重和像素误差位置，无法单独归因于任一改动。","",
           "## 原八项的梯度诊断","",
           "在原模型的三个 EMA 检查点上，用同一批 96 对无增强训练图像，按每批 4 对计算 24 次，表中取中位数。前向使用 BF16 自动混合精度，损失以 FP32 计算。梯度比为各项加权梯度的二范数除以总梯度的二范数再乘 100，分支列只对 head.field 参数计算。不同项的梯度方向可能不同，比值不可相加。这里测量的是梯度裁剪前的局部敏感性，实际 AdamW 更新还取决于历史动量等因素。","",
           "| 损失项 | 第 10 轮梯度比 (%) | 第 60 轮 (%) | 第 150 轮 (%) | 第 60 轮颜色场分支 (%) | 第 60 轮损失值占比 (%) |",
           "|:--|--:|--:|--:|--:|--:|"]
    for k,label in [("charb","Charbonnier"),("ssim","1 − SSIM"),("mse","MSE"),("fft","频谱"),("lab","Lab"),("lpips","LPIPS"),("range","越界"),("tv","TV")]:
        a=s["gradients"]
        v=[a[e][k]["norm_pct"] for e in ("10","60","150")]+[a["60"][k][m] for m in ("field_pct","scalar_pct")]
        lines.append("| "+label+" | "+" | ".join(f"{x:.5f}" for x in v)+" |")
    lines+=["",f"第 60 轮 MSE 与 Charbonnier 的梯度余弦相似度中位数为 {a['60']['mse']['cosine_charb']:.4f}。两者方向较接近。LPIPS 第 10 轮尚未启用。频谱和 Lab 项存在可测梯度，三项方案检验的是整体取舍，未逐项证明二者无效。",""]
    for mode,heading in [("selected","按验证集独立选模"),("epoch60","固定第 60 轮")]:
        lines += ["## "+heading,"","| 目标 | 轮次 | "+" | ".join(names)+" |","|:--|"+"--:|"*8]
        for arm,label in labels.items():
            a=s[mode][arm]
            lines.append(f"| {label} | {a['epoch']} | "+" | ".join(f"{a['means'][k]:.{p}f}" for k,p in zip(metrics,precision))+" |")
        lines+=["","各组减原八项。对同一批测试图像按编号成对重采样 20,000 次，列出平均差值及 95% 百分位区间。越界率差值以百分点计。","","| 指标 | 去除 TV | 精简三项 |","|:--|--:|--:|"]
        for k,p,name in zip(metrics,precision,names):
            row=[name]
            for arm in ("no-tv","compact"):
                z=s[mode][arm]["paired"][k]
                row.append(f"{z['mean']:+.{p}f} [{z['ci'][0]:+.{p}f}, {z['ci'][1]:+.{p}f}]")
            lines.append("| "+" | ".join(row)+" |")
        lines.append("")
    lines+=["参数场 TV 在插值前 12 × 32 × 32 的场上测量，是横纵两个方向相邻绝对差的均值之和。越界率按全部 RGB 分量计算，越界幅度为 |z − ŷ| 在所有位置和通道上的均值。高频 MAE 取一级正交 Haar 的三个高频子带与参考系数的平均绝对差。","","## 解释范围与复核","",
            "相同随机种子无法消除全部训练波动。区间只反映测试图像的抽样变化，未作多重比较校正。区间含零不足以证明等效。各项结论限于本次 UIEB 划分，五域与结构消融的既有结果仍对应原八项。","",
            "原八项位于 runs_v3/ablation_v30/UIEB/WA-Full/，两组新增权重、图像和逐图指标位于 runs_v3/ablation_v30/loss_study/。诊断源数据为 experiments/v30_loss/probe.json 和 fields.json。项目根目录执行 python experiments/v30_loss/analyze.py 可重建统计结果。"]
    return "\n".join(lines).replace("表 5 中，仅去除 TV 后", "仅去除 TV 后")+"\n"

if __name__=="__main__":
    out.mkdir(parents=True,exist_ok=True)
    s=summarize()
    print(json.dumps({k:s[k] for k in ("table","selected","epoch60")},ensure_ascii=False,indent=2))
    note=here/"interpretation.json"
    if note.exists():
        comments=read(note)
        assert comments["fields_sha256"]==sha(here/"fields.json")
        s.update(comments)
        (out/"损失函数精简与验证.md").write_text(report(s,comments),encoding="utf-8")
    (out/"report.json").write_text(json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
