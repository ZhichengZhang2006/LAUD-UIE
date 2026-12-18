# DSW-Net 五域训练与八组测试

[实验包与五份权重](DSW-Net_LAUD_seed42.zip) · [校验值](SHA256SUMS) · [离线交互报告](index.html) · [训练与评测方法](../../experiments/dswnet/README.md) · [权重说明](../../experiments/dswnet/WEIGHTS.md)

2026-12-18 复测。DSW 为按 LAUD-UIE v3.0 划分、种子 42 分别从头训练的 DSW-Net，WA 为项目 fixed4 的 WaveAxial-UIE。两者均沿用各域验证集选择的权重。本次仅更新评测，未重新训练或选模。无参考表中的 input 是原始输入。

## 有参考测试 · 1,411 对

<!--FR-->

按 RGB 全图逐像素计算 MSE_255，即先把预测和参考乘以 255，再对三个通道和所有像素的误差平方取均值。未将预测四舍五入为整数。每张图的 MSE_255 约等于 65,025 × MSE_01。PSNR 按图求均值，不能直接从整组平均 MSE 换算。原始评测文件已记录 MSE_255，本次将它纳入主表与配对分析。[汇总表](summary.csv)另保留 MSE_01、项目 Score 和 EUVP-d 的 554 对去重结果。主表沿用原清单的 555 对。

## 无参考测试 · 435 张

<!--NR-->

UIEB 权重直测 C60 和 U45，EUVP-s 权重直测 EUVP。UIQM、UCIQE 和 8 位亮度熵沿用项目实现。NIQE 和 MUSIQ 使用 pyiqa 0.1.17，MUSIQ 使用 KonIQ-10k 权重。指标模型的文件名与 SHA-256 见 [results.json](results.json)。箭头表示指标方向，熵反映灰度分布的信息量，单独升高不保证视觉质量改善。

## 如何解读差异

- WA 在五个有参考集的平均 MSE_255 均较低。EUVP-d 的 DSW − WA 为 1.95，逐图配对 95% 区间为 [−17.26, 19.17]，差距方向仍不确定。
- DSW 在 C60 和 U45 的平均 NIQE 分别低 0.40 和 0.35。三个无参考集上 DSW 的平均 MUSIQ 均较高，只有 EUVP 的差值区间不含 0，均值差为 2.54，区间为 [2.11, 2.97]。
- [配对差值](bootstrap.csv)按同一测试集的图像 ID 配对，统计 DSW − WA、胜出张数和平局数。按图有放回抽样 10,000 次，种子 42，取 2.5% 和 97.5% 分位点。区间仅反映固定权重下的图像抽样差异，不涵盖训练随机性，未做多重比较校正。

## 数据与核验

[两模型汇总](summary.csv) · [含输入的无参考结果](nr.csv) · [逐图分数](per_image.csv) · [八份原始记录](scores/) · [训练历史和选模记录](training/) · [验证曲线数据](validation.csv) · [权重哈希](weights.json)

两模型均在 RTX 4060 Laptop GPU 上以 FP32、batch 1、RGB 256×256 双线性缩放重跑，DSW 使用原生 torch.fft。将输出裁剪到 [0, 1]，在写出 PNG 前计分，逐图算术平均。原 [A100 结果](a100/)使用可分离 DFT，保留了 EUVP-s/d 的附加 UIQM 和 UCIQE。[两次评测差值](checks.csv)仅比较共有指标。[效率表](efficiency.csv)来自原共享 A100 环境，不能作为本次原生 FFT 的测速结果。

下载 ZIP 并解压后可直接打开同目录的 index.html 查阅每张图的指标。仓库保留数据清单，实验包不分发数据集、逐图 PNG、外部预训练依赖或 WA 权重。复跑时由脚本生成 PNG，WA 权重位于仓库 weights/fixed4。
