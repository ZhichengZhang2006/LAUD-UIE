# DSW-Net 在 LAUD-UIE 五域协议下的复现

模型来自 [Sun 等人的 DSW-Net](https://doi.org/10.1016/j.knosys.2026.116506) 和[作者仓库](https://github.com/ssssh-cv/DSWNet/tree/5b1116a46ba836f051e91296bb3026e82212b6af)。prepare.py 校验、提取 SFWnet 和 SSIMLoss，省去注册器、未用导入和上游测速入口。损失按论文式 (9)–(13) 和 configs/SFW/sfw.py 实现。外部仓库的模型代码在本地构建时生成。

## 评测范围

| 训练域 | 训练 / 验证 / 测试 | 总轮数 | 额外无参考测试 | WaveAxial 对照轮次 |
|---|---|---:|---|---:|
| UIEB | 712 / 89 / 89 | 150 | C60 (60)、U45 (45) | 60 |
| UFO-120 | 1196 / 298 / 120 | 100 | — | 100 |
| EUVP-s | 1744 / 218 / 219 | 80 | EUVP (330) | 80 |
| EUVP-d | 4415 / 550 / 555 | 45 | — | 40 |
| LSUI | 3390 / 425 / 428 | 60 | — | 60 |

每域独立初始化，无跨域微调。对照为本项目 fixed4_v30 的 WA-Full、trio-lab，各域权重先与本地存档核对 SHA-256，再同机重测。EUVP-d 主表使用项目原清单，另存相同输入和参考文件哈希去重后的分数。

- DSW-Net 保留原网络和 4 L1 + 3 (1 − SSIM) + 0.15 对比损失。VGG-19 冻结，ImageNet 归一化，层 1、6、11、20、29 的权重为 1/32、1/16、1/8、1/4、1。预测值在损失前不裁剪。
- 为对齐项目，训练采用 LAUD v3.0 的全图双线性 RGB 256×256、同步 D4 增强、种子 42、AdamW (0.9, 0.99)、权重衰减 0.0001、学习率 0.0003、5 轮预热及余弦衰减、批量 4 累积 2、梯度裁剪 1、EMA 0.998。复用 train_v3 的 EMA、学习率调整、CUDA Graph 与验证函数。丢弃每轮不足 4 张的末批，最后一个完整微批单独收尾时仍按 2 缩放。混合精度采用 BF16，频域分支、小波和损失使用 FP32。论文原 UIEB 800/90、Adam 0.001 和 40,000 步属于另一种实验设置，分数不应直接比较。
- 每 10 轮及末轮验证，验证 batch 8。从第 40 轮起，在最高验证 PSNR 的 0.15 dB 范围内最大化 PSNR + 40 × SSIM − 15 × LPIPS，平局取 PSNR 更高再取更早轮次。每个训练域只将选中 EMA 权重用于测试。

- 有参考主表报告 PSNR、SSIM、LPIPS (VGG v0.1) 和 MSE_255。无参考集对原图及两个模型分别计算 UIQM、UCIQE、NIQE、MUSIQ 和 Entropy。统一 FP32、batch 1，裁剪到 [0,1]，在保存 PNG 前计分。熵使用 8 位亮度直方图。MUSIQ 使用 KonIQ-10k 权重。
- 原训练环境 A100 遇到 CUFFT_INTERNAL_ERROR，fourier.py 为 SFW 模块提供可分离 DFT。check_fft.py 核对各尺度输出和反传，benchmark.py 对每域前四张验证图检查变换误差。原 A100 时延含 DFT 开销，THOP 的两倍 MACs 未覆盖全部变换。2026-12-18 的八组质量分数均在 RTX 4060 Laptop GPU 上重新推理得到，使用原生 torch.fft。

## 结果与权重

[八组结果、置信区间与实验包](../../reports/dswnet_fixed5_20261215/README.md) · [单图推理](WEIGHTS.md)

五份 DSW-Net 权重均由本项目独立训练获得，未使用作者预训练的 DSW-Net。UIEB、UFO-120、EUVP-s、EUVP-d、LSUI 分别选中第 50、100、80、40、60 轮。此次复测未改变任何权重。仅核对分数和重建发布表时，可在仓库根目录执行以下命令，只需 Python 3.11+ 和 NumPy。

```bash
python experiments/dswnet/report.py
```

## 重新推理与评测

按 manifests_v3 中的原相对路径放置数据集，保留仓库 weights/fixed4 下的对照权重。复测环境使用 Python 3.12、PyTorch 2.6.0+cu124、torchvision 0.21.0、pytorch-wavelets 1.3.0、PyWavelets 1.8.0、six、NumPy、Pillow、SciPy、scikit-image、lpips 0.1.4 和 pyiqa 0.1.17。需要 CUDA。首次运行需要下载或预缓存 VGG-16、NIQE 参数和 MUSIQ 权重。后两者默认位于 tmp/nr5_weights，可通过 LAUD_IQA_DIR 指定目录。脚本校验指标文件、模型权重和数据的 SHA-256。

```bash
git clone https://github.com/ssssh-cv/DSWNet.git tmp/dsw_upstream
git -C tmp/dsw_upstream checkout 5b1116a46ba836f051e91296bb3026e82212b6af
python experiments/dswnet/prepare.py tmp/dsw_upstream tmp/dsw_five
python experiments/dswnet/package_weights.py --extract
python experiments/dswnet/rescore.py
python experiments/dswnet/report.py --scores runs_v3/dswnet_rescore_20261218
```

rescore.py 的 --only fr 或 --only nr 可单独运行一类评测。默认输出目录为 runs_v3/dswnet_rescore_20261218。八组 JSON 齐全后，带 --scores 的汇总命令在该目录生成复测表格和 HTML，不改动发布的结果。重建 ZIP 时从仓库根目录执行 python experiments/dswnet/package_weights.py。

## 重新训练

在 Linux 上另需 OpenCV、THOP、VGG-19 权重和支持 BF16 的 GPU。准备好上游源码后另行执行以下命令。训练脚本采用原服务器的 DFT 路径，若要对齐本次评测环境，应使用原生 FFT 单独复测。重新训练得到的文件哈希可能不同，rescore.py 专用于核验已发布的权重。

```bash
python experiments/dswnet/stage.py tmp/dsw_upstream
export LAUD_ROOT="$PWD"
export VGG19_WEIGHTS="$HOME/pre_trained_VGG/vgg19-dcbb9e9d.pth"
bash tmp/dsw_five/run.sh
```
