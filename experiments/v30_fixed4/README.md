# 固定四项训练与复测

在项目根目录执行。需要 Python 3.10–3.12。安装与设备匹配的 PyTorch 和 torchvision，再用 `python -m pip install -e ".[v3,test]"` 补齐依赖。FP32 评测需要 CUDA，LPIPS 首次运行需要 VGG-16 预训练权重。已有缓存可通过 TORCH_HOME 指定。

## 校验与推理

```bash
python experiments/v30_fixed4/reproduce.py --verify-only
python experiments/v30_fixed4/reproduce.py --domain EUVP-s EUVP-d --save-images 5
python experiments/v30_fixed4/reproduce.py
```

第一条命令在 CPU 上校验五个权重文件和 18 份 CSV 的 SHA-256、模型结构和清单行数。第二条命令只评测两个 EUVP 有参考集，分别保存前五张图。第三条命令使用每个数据集对应的原始选中权重复测全部八组。输出默认写入 `runs_v3/reproduce_fixed4/<测试集>/`，包含 `summary.json` 和 `per_image.json`。已有同名复测文件会被更新，另存请传入 `--output`。

[协议文件](../../weights/fixed4/protocol.json)记录权重来源与哈希。图像需按数据集授权自行取得。清单中的路径相对于各自的 CSV，列名为 id、input 和可选的 target。评测只用 test 对应文件。请按 [manifests_v3](../../manifests_v3) 中的文件名、大小写和子目录放置数据。例如 UIEB 输入放在 `Dataset/UIEB/test/input/`，参考图放在 `Dataset/UIEB/test/GT/`。训练时还需要 train 和 val。可用 [文件摘要](../../manifests_v3/hashes) 核查图像内容。

| 清单名 | Dataset 下的目录 | 训练 / 验证 / 测试 | 总轮数 | 选中轮次 |
|---|---|---:|---:|---:|
| UIEB | UIEB | 712 / 89 / 89 | 150 | 60 |
| UFO-120 | UFO-120 | 1196 / 298 / 120 | 100 | 100 |
| EUVP-s | EUVP-Scene | 1744 / 218 / 219 | 80 | 80 |
| EUVP-d | EUVP-Dark | 4415 / 550 / 555 | 45 | 40 |
| LSUI | LSUI | 3390 / 425 / 428 | 60 | 60 |
| C60 | Challenging-60 | — / — / 60 | — | UIEB 60 |
| U45 | U45 | — / — / 45 | — | UIEB 60 |
| EUVP | EUVP | — / — / 330 | — | EUVP-s 80 |

## 从头训练

以下示例训练 UIEB。其他域需同时更换 domain、epochs 和输出目录。每域独立初始化。训练使用支持 BF16 的 CUDA 设备，批量为 4，每两步累积一次梯度。新实验请显式设置损失预设和加权方式。

```bash
python laud_v3/train_v3.py --version v3.0 --arm WA-Full --domain UIEB --loss trio-lab --weighting fixed --epochs 150 --eval-every 10 --seed 42 --batch-size 4 --grad-accum 2 --amp --cudagraph --manifest-dir manifests_v3 --output runs_v3/retrain_fixed4/UIEB
python laud_v3/eval_v3.py --domain UIEB --checkpoint runs_v3/retrain_fixed4/UIEB/best.pt --manifest manifests_v3/UIEB/test.csv --output runs_v3/retrain_fixed4/UIEB/eval
```

目标函数为 Charbonnier + 0.25 × (1 − SSIM) + 0.02 × 归一化 Lab L1 + 0.025 × w(e) × LPIPS-VGG。w(e) 从第 20 轮起逐步增加，第 39 轮达到 1。固定四项不包含 MSE、FFT、TV 和范围惩罚。MSE 仍作为测试指标。

每 10 轮及末轮验证。从第 40 轮起，在距最高验证 PSNR 不超过 0.15 dB 的候选中，按 PSNR + 40 × SSIM − 15 × LPIPS 选取 EMA 权重。未用测试集分数选轮。单次训练种子为 42，跨设备重训可能出现数值差异。

## 结果口径

- [本轮复测](../../reports/fixed4_v30/paired_metrics/fixed4.csv)采用 RGB、PIL 双线性缩放至 256 × 256，输出裁剪到 [0,1] 后直接评分。逐张计算后取均值，MSE 两个尺度相差 65,025 倍。
- EUVP-s、EUVP-d 额外计算 UIQM 和 UCIQE。两项使用项目实现，跨论文比较需先核对实现。无参考三组使用 [eval_nr_v3.py](../../laud_v3/eval_nr_v3.py)。
- [训练配置和各轮日志](../../reports/fixed4_v30/training)保留原始记录。UIEB 的记录生成于引入自适应权重开关之前，固定权重由当时的损失配置确定。
- [早期同域对照](../../reports/fixed4_v30/paired.csv)使用上一轮评测结果。与最新复测的微小差异见[复核表](../../reports/fixed4_v30/paired_metrics/recheck_delta.csv)。
