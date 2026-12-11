# LAUD-UIE 2.2 & 3.0 (`WaveAxial-UIE` · WIP)

LAUD-UIE 是一个水下图像增强研究项目。2.2 保留既有四级 Mamba 编码器和三级解码器，修改恢复头和训练监督。所有 2.2 训练、验证和测试输入均为 RGB 256×256。

**最新演进（3.0 / 3.1）：** [`laud_v3/`](../../laud_v3/) 实现了纯 PyTorch 原生 `WaveAxial-UIE`（极坐标 HVI + 5 级 Haar 小波 U-Net + 局部增强双向轴向/全局 2D FlashAttention + 全局上下文频域解耦物理头 `GC-PhyRefHead`，支持 Colab 与 `CUDAGraph` 加速）。其中 `v3.0` 已完成 UIEB 正式测试（E70 `24.3113 / 0.92164`、E60 `24.3665 / 0.92222`，`10.65 GFLOPs`、`6.81 ms`），`v3.1` 代码已集成并通过 `12/12` 单元测试（`1.91M`、`10.72 GFLOPs`、`6.93 ms`），详细对比与演进见 [综合评估报告（2026-12-10）](../../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md) 与 [`laud_v3/README.md`](../../laud_v3/README.md)。

**首次接手请先读 [项目地图](../START_HERE.md)。** 它解释各版本的关系、源码入口、结果证据和服务器资产位置。当前文档为 `2.2` 归档基线说明（首页最新总览见 [仓库首页](../../README.md)）；[0.1](README.0.1.md) 与 [1.0](README.1.0.md) 各有独立说明。标签记录发布时快照，2.2 的最终实验报告晚于 `2.2` 标签，保存在当前 `main`。

## 版本

| 版本 | 代码与 README | 实验范围 |
| --- | --- | --- |
| 3.0 / 3.1 | [`laud_v3/`](../../laud_v3/) · [说明](../../laud_v3/README.md) · [Colab](../../laud_v3/LAUD_UIE_3_0_Colab.ipynb) | `WaveAxial-UIE`：`v3.0` UIEB 完备实测 + `v3.1` 升级就绪（见 [综合报告](../../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md)） |
| 2.2 | 当前分支 · 归档标签 [`2.2`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/2.2) | LSUI 三模块消融，后续五域长训练与八项测试 |
| 1.0 | [`release/1.0`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/release/1.0) · [版本说明](README.1.0.md) · [原始标签](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/1.0) | MambaCue 特征主干融合、分量蒸馏与部署 |
| 0.1 | [`0.1`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/0.1) · [版本说明](README.0.1.md) | E 系列多视图蒸馏原型 |

## 2.2 的三个候选创新点

1. **自适应软光度子空间恢复（ASPR）**。在局部窗口中用输入 RGB 和常量项构造光度子空间，再用可学习门控抑制该子空间可解释的残差。普通仿射头 AFF 用于隔离软投影的作用。
2. **跨水体算子复合一致性（COC）**。对合成通道仿射扰动，约束两视图的颜色矩阵、偏移和残差按右复合关系变化。包括 M0 在内，各组接受相同双视图恢复监督。
3. **光度隔离的对应关系蒸馏（PICD）**。用配对参考图构造匹配分布及正负间隔，对齐两个增强视图的局部对应关系。该损失的直接梯度经残差和门控路径传播，共享主干仍参与更新。

## 实验结果

**六组均于 2026-11-30 跑满 300 轮。** LSUI 训练/验证包含 2,711/128 对，seed 42，各组从随机初始化训练 300 轮。训练使用 BF16 主干、FP32 恢复头和损失、微批 4、梯度累积 2。每五轮用 FP32 评估 EMA 权重。候选须达到峰值验证 PSNR 减 0.15 dB 的门槛，再按预设组合分数选取一份权重。以下为各组该权重在同一验证集的逐图均值。

| 组别 | 完成轮数 | 选定轮次 | PSNR ↑ dB | SSIM ↑ | LPIPS ↓ | ΔE00 ↓ | UCIQE ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0（Free） | 300 | 300 | 30.0786 | 0.93598 | 0.12379 | 4.7932 | 0.37349 |
| AFF（仿射） | 300 | 295 | 29.9928 | 0.93715 | 0.12179 | 4.6673 | 0.37312 |
| A（ASPR） | 300 | 240 | 30.0237 | 0.93646 | 0.12296 | 4.8016 | 0.37379 |
| AB（ASPR + COC） | 300 | 255 | 29.6900 | 0.93407 | 0.12735 | 4.9933 | 0.37511 |
| AC（ASPR + PICD） | 300 | 205 | 29.9630 | 0.93580 | 0.12529 | 4.8193 | 0.37335 |
| ABC（三模块） | 300 | 265 | 29.4540 | 0.93167 | 0.13249 | 5.2073 | 0.37540 |

A 相比 AFF 提高 0.031 dB，但 SSIM、LPIPS 和 ΔE00 较弱。AB 相比 A 的 UCIQE 上升，另四项变差。AC 的五项指标均弱于 A。ABC 的 UCIQE 最高，但相对 M0 低 0.625 dB，同时 SSIM、LPIPS 和 ΔE00 较弱。单种子结果暂未支持三个模块的联合收益。

AFF 的预设联合验证分数为 76.4934，M0 为 76.4789。该差距用于选择正式评价候选。随后用同种子、同划分和同轮数比较 M0 与 AFF：UIEB 500 轮、LSUI 400 轮、UFO-120 500 轮、EUVP-s 450 轮、EUVP-d 350 轮，每个域的两个方法均完整运行，并完成八项正式测试。

截至 2026-12-09，M0 与 AFF 的五域长训练和八项正式测试全部完成。完整协议、逐项结果及结论见 [2.2 实验报告](../../reports/LAUD_UIE_2.2_FINAL_EXPERIMENT_REPORT_2026-12-09.md)，原始正式汇总见 [M0](../../reports/LAUD_UIE_2.2_formal_M0_s42_summary.json) 和 [AFF](../../reports/LAUD_UIE_2.2_formal_AFF_s42_summary.json)。AFF 在 UIEB 测试的 PSNR 为 24.4832 dB，M0 为 24.2391 dB；在 LSUI、UFO-120、EUVP-s 的 PSNR 则较 M0 低。EUVP 启动前发现跨划分的完全重复样本。优先保留测试集，其次保留验证集，两个方法统一采用修订清单。EUVP-s 的训练集由 1,748 对调整为 1,744 对，验证集仍为 218 对。EUVP-d 的训练集由 4,440 对调整为 4,415 对，验证集由 555 对调整为 550 对。所有测试集原样保留。排除记录及清单 SHA-256 位于 `school-gpu2:/home/user/laud_v22_20261125/formal_manifests/euvp_isolation.json`。

结果来源为 `school-gpu2:/home/user/laud_v22_20261125/runs/LSUI_ablation/{组别}_s42/selection.json` 及 `train_history.json`。版本发布采用已部署的训练源文件，现有实验继续记入该目录。

## 代码和复现

| 入口 | 用途 |
| --- | --- |
| [`laud_v22/model_v22.py`](../../laud_v22/model_v22.py) 与 [`losses_v22.py`](../../laud_v22/losses_v22.py) | 软投影、恢复头、双视图损失和训练期开关 |
| [`data_v22.py`](../../laud_v22/data_v22.py) 与 [`metrics_v22.py`](../../laud_v22/metrics_v22.py) | 固定尺寸清单读取、重复检查与原指标接口 |
| [`run_lsui.sh`](../../laud_v22/run_lsui.sh)、[`run_formal.sh`](../../laud_v22/run_formal.sh) 与 [`train_v22.py`](../../laud_v22/train_v22.py) | 六组消融、五域长训练、EMA、选模和断点恢复 |
| [`freeze_formal.py`](../../laud_v22/freeze_formal.py)、[`make_configs.py`](../../laud_v22/make_configs.py)、[`evaluate_v22.py`](../../laud_v22/evaluate_v22.py) | 冻结五域清单、生成配置、按训练域路由八项测试 |
| [`resolve_euvp_overlaps.py`](../../laud_v22/resolve_euvp_overlaps.py) | 在 EUVP 两个正式对照启动前排除跨划分的重复项 |

使用 Python 3.10+、可运行 `mamba_ssm` 的 CUDA 环境，以及 LPIPS、Pillow、scikit-image 和原仓库的指标资源。`run_lsui.sh` 使用学校服务器的 HVI 环境和已有数据，可从每组最后提交的 epoch 继续。其他机器可自行生成同格式配置。每个有参考 CSV 的列为 `id,input,target`，无参考 CSV 使用 `id,input`，相对图像路径以 CSV 所在目录为基准。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python laud_v22/make_configs.py --data-root MANIFESTS --runs-root RUNS \
  --metric-repo MAMBACUE_METRICS_REPO --output configs_v22
python laud_v22/train_v22.py --config configs_v22/LSUI.json \
  --arm M0 --epochs 300 --seed 42 --output runs/LSUI_ablation/M0_s42
```

`run_formal.sh` 为 M0 和 AFF 分别生成评测配置，并在两组五域权重齐全后启动正式评价。C60 和 U45 使用 UIEB 的同一份权重，EUVP 无参考集使用 EUVP-s 权重。正式训练总日志位于 `school-gpu2:/home/user/laud_v22_20261125/formal_queue.log`。
