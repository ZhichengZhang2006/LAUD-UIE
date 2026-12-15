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

每域独立初始化，无跨域微调。对照为本项目 fixed4_v30 的 WA-Full、trio-lab，各域权重先与本地存档核对 SHA-256，再同机重测。服务器四个 best.pt 为空，使用哈希与本地 best.pt 一致的 candidates/epoch_*.pt。EUVP-d 主表使用项目原清单，另存相同输入和参考文件哈希去重后的分数。

- DSW-Net 保留原网络和 4 L1 + 3 (1 − SSIM) + 0.15 对比损失。VGG-19 冻结，ImageNet 归一化，层 1、6、11、20、29 的权重为 1/32、1/16、1/8、1/4、1。预测值在损失前不裁剪。
- 为对齐项目，训练采用 LAUD v3.0 的全图双线性 RGB 256×256、同步 D4 增强、种子 42、AdamW (0.9, 0.99)、权重衰减 0.0001、学习率 0.0003、5 轮预热及余弦衰减、批量 4 累积 2、梯度裁剪 1、EMA 0.998。复用 train_v3 的 EMA、学习率调整、CUDA Graph 与验证函数。丢弃每轮不足 4 张的末批，最后一个完整微批单独收尾时仍按 2 缩放。混合精度采用 BF16，频域分支、小波和损失使用 FP32。论文原 UIEB 800/90、Adam 0.001 和 40,000 步属于另一种实验设置，分数不应直接比较。
- 每 10 轮及末轮验证，验证 batch 8。从第 40 轮起，在最高验证 PSNR 的 0.15 dB 范围内最大化 PSNR + 40 × SSIM − 15 × LPIPS，平局取 PSNR 更高再取更早轮次。每个训练域只将选中 EMA 权重用于测试。
- 测试使用项目 EvaluatorV3、underwater_metrics_v3 和既有八组脚本的读图、熵计算函数。FP32 单图推理，裁剪到 [0,1]，量化前逐图计分再取算术平均。完整图像以 PNG 保存。EUVP-s/d 额外计算 UIQM、UCIQE。无参考集另含亮度熵。置信区间为单次训练的逐图配对 bootstrap，种子 42，重复 10,000 次。
- 实验环境中 HVI 和 CDF_FFT 的原生 cuFFT 都报 CUFFT_INTERNAL_ERROR。fourier.py 仅为 SFW 模块替换 rfft2、irfft2 和 fft2，按等价可分离矩阵实现。check_fft.py 对照 CPU 原生变换核验各尺度输出及反传，benchmark.py 对每域最终权重再比较前 4 张验证图。项目 profile_efficiency 使用 THOP 的两倍 MACs，未覆盖全部变换。共享 A100 的时延含 DFT 实现开销，不代表原生 FFT 性能。

## 本地复现

本仓库的[阶段性结果](../../reports/dswnet_fixed5_20261215/summary.csv)仅覆盖 UIEB 训练和 C60、U45 直测。上表列出完整计划。请以结果表实际包含的行判断完成范围。

使用 Linux 和已配置好 PyTorch、torchvision、pytorch-wavelets、OpenCV、LPIPS 的 CUDA 环境，另备 VGG-19 权重。以下命令从仓库根目录运行。构建脚本按提交和文件哈希检查上游源码，生成的代码仅放在本机 tmp 目录中。

```bash
git clone https://github.com/ssssh-cv/DSWNet.git tmp/dsw_upstream
git -C tmp/dsw_upstream checkout 5b1116a46ba836f051e91296bb3026e82212b6af
python experiments/dswnet/stage.py tmp/dsw_upstream
export LAUD_ROOT="$PWD"
export VGG19_WEIGHTS="$HOME/pre_trained_VGG/vgg19-dcbb9e9d.pth"
bash tmp/dsw_five/run.sh
```

上述命令会按计划运行全部五个训练域。原服务器的同步工具、训练断点和数据不在公开仓库中。
