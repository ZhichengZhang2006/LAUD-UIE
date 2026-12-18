# CCM-Net 在 LAUD-UIE 独立训练协议下的复现

本实验沿用项目五域协议，按要求跳过 LSUI。模型沿用[本仓库的 CCM-Net 论文复现](../README.md)及其 L1、灰度 SSIM 和冻结 VGG-19 对比损失。每域重新初始化，不使用之前混合数据训练出的增强权重。WA 表示项目已有的 WaveAxial-UIE 对照，四份权重按 weights/fixed4/protocol.json 核验并在同机重测。

| 训练域 | 训练 | 验证 | 测试 | 轮数 | 额外无参考测试 |
|---|---:|---:|---:|---:|---|
| UIEB | 712 | 89 | 89 | 150 | C60、U45 |
| UFO-120 | 1196 | 298 | 120 | 100 | — |
| EUVP-s | 1744 | 218 | 219 | 80 | EUVP |
| EUVP-d | 4415 | 550 | 555 | 45 | — |

## 有参考四指标

[四域对照表](../../../reports/ccmnet_fixed4_20261217/G5_comparison.md)和[完整精度 CSV](../../../reports/ccmnet_fixed4_20261217/paired_comparison.csv)报告 PSNR ↑、SSIM ↑、LPIPS ↓ 和 MSE_255 ↓。G5 采用 A100 存档测试结果，CCM-Net 与历史 WA 使用本地测试结果。

对预测和参考 RGB 浮点值分别裁剪至 [0,1] 并乘以 255，逐图计算全部像素和通道上的均方误差，在 PNG 取整前计分。MSE_255 与 MSE_01 × 65,025 在浮点误差内一致。测试集取逐图算术平均，不能从平均 PSNR 直接反推。四域等权均值和 983 对图像等权均值分别列出。主表保留 EUVP-d 的 555 对样本，去重结果单列。选模仍使用原验证规则。

## 无参考五指标复测

[三组测试结果](../../../reports/ccmnet_fixed4_20261217/nr5/README.md)按 UIQM、UCIQE、NIQE、MUSIQ、Entropy 排列。NIQE 越低越好。三组测试均采用同机 FP32 推理，直接对浮点输出计分。固定四项损失和有参考测试协议不变。

在原有运行环境中安装 pyiqa==0.1.17。首次使用从 IQA-PyTorch 官方权重库获取 NIQE 参数和 MUSIQ KonIQ-10k 权重，代码校验 SHA-256。可用 LAUD_IQA_DIR 指向已下载的文件。请从[已归档的主分支权重目录](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/40fabe91833d89cc02adb34dc80d82202c81e060/weights)取 g5_bahvi_full、r3_ba2hvi_lca、v30_a100 三个目录的 protocol.json、UIEB.pt 和 EUVP-s.pt，保留原相对路径。

以下命令使用已发布的 CCM-Net 压缩包、原始测试图和各模型权重，不需要重新训练。第一步将结果保存在 runs_v3/ccmnet_fixed4_20261217/nr5 下。已完成的记录会被复用，如需重算，请将该缓存另存。第二步刷新 reports/ccmnet_fixed4_20261217 的表格和压缩包。复测脚本限本次发布的数据与权重。

```bash
python -Bu experiments/ccmnet/fixed4/eval_nr5.py
python -B experiments/ccmnet/fixed4/report_nr5.py
```

## 运行

从仓库根目录运行，数据按 manifests_v3 清单放置。使用 Python 3.12、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、LPIPS 0.1.4、NumPy 2.5.4、Pillow 13.0.0、scikit-image 0.26.0、THOP 0.1.1。需要支持 BF16 和 CUDA Graph 的 GPU。请在 torch.hub.get_dir() 的 checkpoints 子目录准备 torchvision 的 vgg19-dcbb9e9d.pth 与 vgg16-397923af.pth。启动命令会校验数据、依次训练并测试各域，最后打包。训练中断后用同一命令从最近完整轮次继续。请保留 Python 断言。

```bash
python -Bu experiments/ccmnet/fixed4/run.py
python -B experiments/ccmnet/fixed4/status.py
```

- 校验清单和原始文件 SHA-256。每份权重对应的训练、验证、测试之间不得有相同文件哈希，包括对应的无参考测试。哈希检查无法识别重新编码或裁剪后的近似图片。
- RGB 全图双线性缩放至 256×256，训练时同步 D4 增强。种子 42，AdamW (0.9, 0.99)，权重衰减 0.0001，峰值学习率 0.0003，预热 5 轮后余弦衰减。批量 4，梯度累积 2，裁剪范数 1，EMA 0.998。丢弃不足 4 张的末批，奇数个完整微批时末次仍按 2 缩放。模型使用 BF16 自动混合精度，损失使用 FP32。
- 每 10 轮及最后一轮验证，验证批量 8。从第 40 轮起，在验证 PSNR 距最高值不超过 0.15 dB 的候选中最大化 PSNR + 40 × SSIM − 15 × LPIPS。平局优先 PSNR 更高，再选更早的轮次。测试集只用于选定权重后的评测。
- 测试用 FP32 单图推理，输出裁剪到 [0,1]，量化前用项目 EvaluatorV3 和 underwater_metrics_v3 逐图计分再取平均。无参考集另计 8 位亮度熵。EUVP-d 主表保留 555 张，另附按输入和参考图哈希对去重后的 554 张结果。逐图配对 bootstrap 采用种子 42，重复 10,000 次，报告 CCM 减 WA 的 95% 百分位区间。区间只反映本次训练下的图像抽样变动。
- 结果目录为 reports/ccmnet_fixed4_20261217。压缩包附四个验证选出的 EMA 权重、训练曲线数据、验证记录、测试汇总、逐图指标、区间估计、效率测量和校验和。THOP 估算为两倍 MACs，可能遗漏部分算子。原始数据、增强 PNG 和恢复用优化器状态留在本地。增强图在 runs_v3/ccmnet_fixed4_20261217 下对应训练域的 eval 目录中。

解压 CCM-Net-LAUD-fixed4.zip 后，在仓库根目录按以下方式加载权重。将 archive 改为解压位置。

```python
import torch
from experiments.ccmnet.model import CCMNet

ck = torch.load("archive/weights/UIEB.pt", map_location="cpu", weights_only=True)
model = CCMNet().eval()
model.load_state_dict(ck["weights"], strict=True)
print(ck["domain"], ck["epoch"], ck["val"])
```
