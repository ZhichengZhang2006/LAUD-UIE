# LAUD-UIE (`v3.1` · `WaveAxial-UIE`)

面向**高画质、轻量高速**水下图像增强（Underwater Image Enhancement, UIE）的开源研究仓库。本项目完整记录了从多视图蒸馏（`0.1`）、Mamba 主干融合（`1.0`）、光度/几何一致性基线（`2.2`）演进至新一代纯 PyTorch 原生架构 **`LAUD-UIE 3.0 / 3.1 (WaveAxial-UIE)`** 的全过程。

最新 **`WaveAxial-UIE`** 彻底移除了对 Linux 编译版 `mamba_ssm` 的平台依赖，在消费级 GPU（RTX 4060 Laptop 8 GB）与 Google Colab 上即可完成高效训练与 **`~144–147 FPS`**（`6.81–6.93 ms/img`）FP32 实时推理；在 `UIEB` 正式测试集上，**`v3.0`** 以 **`10.65 GFLOPs`**（较 `2.2 / MambaCue` 降低 >42% 算力）取得 **`SSIM 0.92222 / PSNR 24.3665 dB`**，超越 `LAUD-UIE 2.2 AFF` 的 SSIM（`0.92089`），并完成了 `v3.1` 机理验证对照与 `C60 / U45` 无参考评测。经对比验证后正式**锁定 `v3.0`** 作为五域有参考 + 三域无参考主实验基准。

> 首次接手建议先浏览 [项目地图](docs/START_HERE.md) 与 [2026-12-10 综合评估报告](reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md)。

---

## 一、仓库目录结构

```text
LAUD-UIE/
├── laud_v3/                  # 最新主线：LAUD-UIE 3.0 / 3.1 (WaveAxial-UIE，纯 PyTorch 原生)
├── laud_v22/                 # 2.2 归档基线（M0 / AFF / A-B-C 消融与五域正式训练脚本）
├── luad_uie/                 # 0.1 原型与 1.0 MambaCue 特征主干融合核心包
├── configs/                  # 0.1 / 1.0 阶段历史 YAML 配置
├── tests/                    # 0.1 / 1.0 阶段单元测试
├── reports/                  # 核心实验报告、2.2 五域正式汇总与 3.0 UIEB 实测 JSON
│   └── archive_v01_v10/      # 2026-11 早期阶段性实验报告与日志归档
├── docs/
│   ├── START_HERE.md         # 跨版本项目地图与复现/资产索引
│   ├── versions/             # 历史版本独立说明（README.0.1 / 1.0 / 2.2）
│   └── archive/              # 早期设计文档与阶段性总览归档
├── legacy/                   # 早期 v0.1 / v1.0 阶段运行脚本、e_series 与验证日志
├── pyproject.toml            # 项目元数据与依赖定义（v3.1.0）
└── README.md                 # 当前首页：最新模块说明与全量实验结果
```

---

## 二、最新架构核心模块与创新点（`laud_v3/` · `WaveAxial-UIE`）

### 1. 三大核心方法论创新
1. **无奇点极坐标 HVI 色彩-亮度解耦编码与正交 Haar 小波门控跳连**
   - **`rgb_to_hvi_features`**：零额外参数将输入 RGB 映射为连续无色相奇点的 6 通道 `[R, G, B, I, H, V]`，解耦照度分量与极坐标色度矢量，消除传统 HSV 在色相边界的梯度不连续。
   - **`HaarDownsample` + `WaveSkipFuse`**：使用单分组卷积实现精确正交 2×2 Haar 离散小波变换，无损拆分低频色偏分量 $LL$ 与高频纹理细节 $[LH, HL, HH]$；跳连时仅对 $LL$ 施加由解码端语义引导的轻量 FiLM 调制以滤除浅层色偏与水体散射雾翳，同时完整保留高频边缘并通过 `haar_idwt` 无损重构。
2. **多尺度双向轴向-全局 2D 混合注意力主干（`WaveAxialUIE`）**
   - **高分辨率保边阶段（256×256, 128×128，`DenseResBlock`）**：采用稠密 3×3 Conv-GN-SiLU + Squeeze-Excite + 方向条带深度卷积（`1×7 + 7×1`），保证高分辨率结构锐度与高 SSIM。
   - **中分辨率局部增强双向轴向注意力（64×64, 32×32，`LE-AxialAttn` / `AxialAttnBlock`）**：引入 3×3 深度可分离 `qkv_dw` 增强局部空间感知，结合 PyTorch 原生融合 FlashAttention（`F.scaled_dot_product_attention`）并行执行行向 + 列向全长交互，以零远程衰减的 2D 传播取代串行四向 1D Mamba 扫描，并在 `v3.1` 中引入 CUDAGraph 安全的 `DropPath`。
   - **瓶颈全 2D 全局自注意力（16×16，$N=256$，`Global2DAttnBlock`）**：以极低开销建立整图所有空间块间的全局关联，捕获全局背景光与场景深度衰减布局。
3. **全局上下文频域解耦物理光学头与双域联合监督（`GC-PhyRefHead` + `DualDomainLoss`）**
   - **`PhyRefHead`（严格 FP32，`v3.1` 升级为 `GC-PhyRefHead`）**：预测宽动态对角逆衰减增益（$\exp(1.5\tanh)\in[0.22, 4.48]$，突破 `2.2 AFF` 的 $2.46\times$ 上限）、跨通道光谱补偿矩阵与光滑偏置场，零初始化保证恒等起点（$\hat{J}=I$）。在 `v3.1` 中融合解码器 `d4`（1/8 尺度全局上下文）共同估计光学场，并对高频细节支路施加**显式零直流约束**（`r_hf = r_raw - mean(r_raw)`），彻底隔离全局校色与局部细节修复的职责。
   - **双域协同损失与防过拟合策略**：在干净单域 D4 八重无损对称增强 + `v3.1` 无模糊配对 `CutMix` 下，结合 `Charbonnier + MSE + (1-SSIM) + 2D FFT 频谱幅相 + Lab 色彩 + 渐进 VGG LPIPS`，并在 `v3.1` 中增设 `photo_weight`（监督独立物理分支 $J_{\text{phy}}$）、`ll_color_weight`（抑制低频通道色偏）与 `r_lf_weight`（限制高频支路低频漂移）。

### 2. `laud_v3/` 模块索引

| 文件 | 核心类 / 函数 | 职责说明 |
| :--- | :--- | :--- |
| [`laud_v3/model_v3.py`](laud_v3/model_v3.py) | `WaveAxialUIE`, `AxialAttnBlock`, `Global2DAttnBlock`, `WaveSkipFuse`, `PhyRefHead`, `DropPath`, `build_v3_model` | `WaveAxial-UIE v3.0 / v3.1` 网络实现，支持 `v3.0` 旧权重向后兼容加载 |
| [`laud_v3/losses_v3.py`](laud_v3/losses_v3.py) | `DualDomainLoss`, `LossV3Config`, `ssim_gaussian`, `fft_loss` | 空间-频谱-Lab-LPIPS-物理头解耦双域损失（全 FP32，CUDAGraph 安全） |
| [`laud_v3/data_v3.py`](laud_v3/data_v3.py) | `ManifestDataset256` | exact-256×256 RAM 缓存与无损 D4 八重对称增强（训练/测试视野零失配） |
| [`laud_v3/metrics_v3.py`](laud_v3/metrics_v3.py) | `EvaluatorV3`, `profile_efficiency`, `select_best_epoch` | 统一 FP32 `PSNR / SSIM / LPIPS / MSE` 评测与 `Params / GFLOPs / CUDAGraph` 性能分析 |
| [`laud_v3/train_v3.py`](laud_v3/train_v3.py) | `ARM_PRESETS`, `apply_cutmix`, `capture_train_graph`, `EMA` | CUDAGraph + BF16 AMP 加速训练入口，支持四组受控消融与五域独立训练 |
| [`laud_v3/eval_v3.py`](laud_v3/eval_v3.py) | CLI 有参考评测脚本 | 加载 checkpoint 执行独立 FP32 `batch=1` 评测、CUDAGraph 测速与样张导出 |
| [`laud_v3/eval_nr_v3.py`](laud_v3/eval_nr_v3.py) | CLI 无参考评测脚本 | 对 `C60 / U45 / EUVP` 计算本地独立 `UIQM / UCIQE / Entropy` 与相对原图提升量 |
| [`laud_v3/run_v30_formal_suite.py`](laud_v3/run_v30_formal_suite.py) | 断点续跑总控脚本 | 使用锁定 `v3.0` 依次完成 `UFO-120 -> EUVP-s + EUVP NR -> LSUI -> EUVP-d` 并同步汇总 JSON |
| [`laud_v3/prepare_local_manifests.py`](laud_v3/prepare_local_manifests.py) | SHA-256 去重生成器 | 保护测试集与验证集的前提下生成五域有参考 + 三域无参考清单 |
| [`laud_v3/tests_v3.py`](laud_v3/tests_v3.py) | 14 项单元与 GPU 基准测试 | 覆盖 Haar 可逆性、HVI、零均值物理头、旧权重兼容、CutMix、NR 指标、`v3.0` 锁定预设与 CUDAGraph |
| [`laud_v3/LAUD_UIE_3_0_Colab.ipynb`](laud_v3/LAUD_UIE_3_0_Colab.ipynb) | Colab 端到端训练笔记本 | 支持挂载 Google Drive 执行 `v3.1` 消融与五域训练 |

---

## 三、最新实验结果对比（Experimental Results）

> **口径说明**：所有 `laud_v22` 与 `laud_v3` 结果均在 `256×256` RGB、FP32 `batch=1` 下逐图求均值计算。历史 `MambaCue` 指标取自 [mambacue_workbook_reference.json](reports/mambacue_workbook_reference.json)（划分协议不同，仅作历史参照）。

### 表 1：UIEB（n=89）正式测试集画质与计算效率对比

| 模型 / 版本 | 参数量 | 计算量 (GFLOPs) | 推理延迟 (ms/img) | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | MSE (0–255) ↓ | 状态 / 备注 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **MambaCue**（工作簿参照） | 1.855–1.866M | 18.33–164.49 G | 28.86–58.86 ms（高端卡） | 24.3785 | **0.9245** | — | **366.43** | 历史参照（不同协议） |
| **LAUD-UIE 1.0 Free** | — | — | — | 23.4445 | 0.90958 | 0.12226 | — | 200 ep（ΔE00 `8.5190`） |
| **LAUD-UIE 2.2 M0** | ~1.86M | > 18.33 G | > 28.86 ms | 24.2391 | 0.91637 | 0.11410 | — | 500 ep 选 E145（ΔE00 `7.8008`） |
| **LAUD-UIE 2.2 AFF** | ~1.86M | > 18.33 G | > 28.86 ms | **24.4832** | 0.92089 | **0.11378** | — | 500 ep 选 E130（ΔE00 `7.6019`） |
| **LAUD-UIE 3.0 v1** (`V3-Full`) | **1.7334M** | 11.263 G | 9.928 ms（4060 CUDAGraph） | 23.8599 | 0.91771 | 0.12509 | 423.58 | 80 ep 选 E40 |
| **LAUD-UIE 3.0 v2** (`PhyLUT-SpecNet`) | 2.0588M | 12.023 G | 11.14 ms（4060 CUDAGraph） | 23.9855 | 0.91292 | 0.12846 | — | 80 ep 中断，E60 测 |
| **LAUD-UIE 3.0 v3 (`WaveAxial-UIE`, E70)** | 1.8727M | **10.6472 G** | **6.806 ms**（4060 CUDAGraph） | 24.3113 | 0.92164 | 0.11929 | 415.91 | 150 ep 综合选模（[summary](reports/LAUD_UIE_3.0_v3_UIEB_summary.json)） |
| **LAUD-UIE 3.0 v3 (`WaveAxial-UIE`, E60)** | 1.8727M | **10.6472 G** | **6.806 ms**（4060 CUDAGraph） | 24.3665 | **0.92222** | 0.12005 | 405.18 | 验证峰值 PSNR 轮次实测 |
| **LAUD-UIE 3.0 v3.1 (`best.pt` @ E100)** | 1.9058M | 10.7205 G | 7.265 ms（4060 CUDAGraph） | 23.9138 | 0.91806 | 0.12263 | 453.80 | 120 ep 选 E100（[summary](reports/LAUD_UIE_3.0_v31_UIEB_summary.json)）；E105 `23.9134 / 0.91782` |

### 表 2：五个有参考数据集跨版本全量对比

| 数据集（测试张数） | 模型 / 版本 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | MSE (0–255) ↓ | ΔE00 ↓ | 选定轮次 / 备注 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **UIEB** (89) | MambaCue / 2.2 M0 / 2.2 AFF | 24.3785 / 24.2391 / **24.4832** | **0.9245** / 0.91637 / 0.92089 | — / 0.11410 / **0.11378** | **366.43** / — / — | — / 7.8008 / **7.6019** | E145 / E130 |
| | **3.0 v3 (`WaveAxial-UIE` E70 / E60)** | 24.3113 / 24.3665 | 0.92164 / **0.92222** | 0.11929 / 0.12005 | 415.91 / 405.18 | — | 150 ep 实测 |
| **LSUI** (428) | MambaCue / 2.2 M0 / 2.2 AFF | **31.4088** / 30.8725 / 30.7586 | **0.9359** / 0.93196 / 0.93301 | — / 0.11981 / **0.11958** | **98.34** / — / — | — / **4.2108** / 4.2109 | E395 / E335（`3.0` 待测） |
| **UFO-120** (120) | MambaCue / 2.2 M0 / 2.2 AFF | **28.6144** / 28.1089 / 27.8903 | **0.8794** / 0.87663 / 0.87550 | — / 0.18459 / **0.18270** | **112.85** / — / — | — / **4.6740** / 4.7329 | E360 / E370（`3.0` 待测） |
| **EUVP-s** (219) | MambaCue / 2.2 M0 / 2.2 AFF | 25.7496 / **29.2688** / 29.1921 | 0.8400 / **0.90577** / 0.90556 | — / **0.16481** / 0.16528 | 202.95 / — / — | — / **3.9801** / 4.0231 | E390 / E335（`3.0` 待测） |
| **EUVP-d** (555) | MambaCue / 2.2 M0 / 2.2 AFF | 22.6687 / 22.9153 / **22.9476** | 0.9112 / 0.91371 / **0.91372** | — / 0.24273 / **0.24265** | 540.96 / — / — | — / 10.9499 / **10.9038** | E85 / E80（`3.0` 队列推进中） |

### 表 3：三域无参考测试集（`C60 / U45 / EUVP`，`v3.0` 独立本地口径 vs `2.2`）

> 口径说明：`3.0 v3` 采用独立本地实现的 FP32 256×256 `UIQM` (Panetta 2016) / `UCIQE` (Yang 2015) / `8-bit Entropy`（不含服务器 `URanker/NIQE` 权重，且 `UIQM` 缩放系数与 `2.2` 服务器 `utils.metrics` 不同，故仅以 `Input → Output (+Δ)` 呈现自身增益；`UCIQE` 与 `Entropy` 与标准区间一致）。

| 数据集（图数；权重源） | 版本 / 对比项 | UIQM ↑ | UCIQE ↑ | Entropy ↑ | 汇总 JSON |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **C60** (60；UIEB) | Raw Input → **`WaveAxial-UIE v3.0`** | `23.2129 → 44.4157` (**`+21.2028`**) | `0.36074 →` **`0.38914`** (`+0.02840`) | `6.4275 → 7.3296` (`+0.9021`) | [C60 NR](reports/LAUD_UIE_3.0_v3_NR_C60_summary.json) |
| **U45** (45；UIEB) | Raw Input → **`WaveAxial-UIE v3.0`** | `35.2016 → 43.0631` (**`+7.8615`**) | `0.36432 →` **`0.42470`** (`+0.06038`) | `6.7550 → 7.5813` (`+0.8264`) | [U45 NR](reports/LAUD_UIE_3.0_v3_NR_U45_summary.json) |
| **EUVP** (330；EUVP-s) | Raw Input → `WaveAxial-UIE v3.0` | *待 EUVP-s 完成后评测* | *—* | *—* | — |

### 关键实验发现与锁定 `v3.0` 的工程决策
- **`v3.0` 画质与效率优势兼得**：`WaveAxial-UIE v3.0` 以 **`10.6472 GFLOPs`** 与 **`6.806 ms`** 推理延迟大幅领先 `2.2 / MambaCue`，在 UIEB 上 `SSIM`（`0.92222 / 0.92164`）已优于 `2.2 AFF`（`0.92089`），在 `C60 / U45` 上 `UCIQE` 分别达 **`0.38914`** 与 **`0.42470`**（优于 `2.2` 的 `0.38860 / 0.38638` 与 `0.41086 / 0.41123`）。
- **`v3.1` 120 轮实测对照与机理收获**：`v3.1` 成功将独立物理分支 `j_phy PSNR` 从 `17.3379 dB` 大幅拉升至 **`22.7099 dB`（`+5.37 dB`）**、Haar 高频误差 `HF_MSE` 从 `0.000228` 降至 **`0.000216`**，并将验证后期过拟合回落从 `-0.6211 dB` 压至 **`-0.0290 dB`**；但因 712 张小样本上叠加 `CutMix + DropPath + 10× wd + 零直流 r_hf` 过重，引发 R 通道低频欠拟合（`E100` 测试 `23.9138 dB / 0.91806 / 0.12263`）。因此主实验表正式**锁定综合指标最佳的 `v3.0`**，并由 `run_v30_formal_suite.py` 推进其余四域全量实验。

---

## 四、快速开始与复现（`LAUD-UIE 3.0 / 3.1`）

环境要求：Python `3.10+`、PyTorch `2.4+`（CUDA）、`lpips`、`scikit-image`、`thop`、`pytest`（**不再需要 `mamba_ssm`**）。

```bash
# 1. 运行单元、向后兼容、NR 指标与 CUDAGraph / 效率基准测试（14 项）
pytest laud_v3/tests_v3.py -v -s

# 2. 生成 SHA-256 跨划分防泄漏五域有参考 + 三域无参考数据清单
python laud_v3/prepare_local_manifests.py --root Dataset --output manifests_v3

# 3. 使用正式锁定的 v3.0 在单域独立训练 WA-Full（可选消融组：WA-Base, WA+Attn, WA+Attn+HVIWave, WA-Full）
python laud_v3/train_v3.py --version v3.0 --domain UIEB --arm WA-Full \
  --manifest-dir manifests_v3 --output runs_v3/UIEB_wa/WA-Full \
  --epochs 150 --batch-size 4 --grad-accum 2 --eval-every 10 --seed 42 --cudagraph

# 4. 独立 FP32 batch=1 有参考 / 无参考评测（或直接运行 run_v30_formal_suite.py 串行断点续跑四域）
python laud_v3/eval_v3.py --checkpoint runs_v3/UIEB_wa/WA-Full/best.pt \
  --manifest manifests_v3/UIEB/test.csv --domain UIEB \
  --output runs_v3/UIEB_wa/eval_WA-Full --save-images 10

python laud_v3/eval_nr_v3.py --checkpoint runs_v3/UIEB_wa/WA-Full/best.pt \
  --manifest manifests_v3/C60/test.csv --domain C60 \
  --output runs_v3/formal_v30/eval_nr/C60 --save-images 10
```

如需在 **Google Colab（T4 / L4 / A100）+ Google Drive** 上运行，请直接使用 [`laud_v3/LAUD_UIE_3_0_Colab.ipynb`](laud_v3/LAUD_UIE_3_0_Colab.ipynb)。

---

## 五、历史版本与归档索引

| 版本 | 代码路径 / 快照 | 独立说明与详细报告 | 核心定位与已验证结论 |
| :--- | :--- | :--- | :--- |
| **3.0 / 3.1（当前最新）** | [`laud_v3/`](laud_v3/) | [`laud_v3/README.md`](laud_v3/README.md) · [2026-12-10 综合报告](reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md) | 纯 PyTorch `WaveAxial-UIE`：`v3.0` UIEB 已实测；`v3.1` 完成升级与单测待五域全量跑满 |
| **2.2（正式基线）** | [`laud_v22/`](laud_v22/) · 标签 [`2.2`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/2.2) | [README 2.2](docs/versions/README.2.2.md) · [2.2 最终报告](reports/LAUD_UIE_2.2_FINAL_EXPERIMENT_REPORT_2026-12-09.md) · [M0](reports/LAUD_UIE_2.2_formal_M0_s42_summary.json) / [AFF](reports/LAUD_UIE_2.2_formal_AFF_s42_summary.json) | 完备五域长训练与八项测试；AFF 在 UIEB 领先 `M0`（`+0.244 dB`），LSUI 三模块 `ASPR/COC/PICD` 独立增益未证实 |
| **1.0（Mamba 融合）** | [`luad_uie/`](luad_uie/) · [`release/1.0`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/release/1.0) · 标签 [`1.0`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/1.0) | [README 1.0](docs/versions/README.1.0.md) | `MambaCue` 主干融合与分量蒸馏；UIEB 200 轮 `Free` 达 `23.4445 dB / 0.90958` |
| **0.1（多视图原型）** | [`luad_uie/`](luad_uie/) · 标签 [`0.1`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/0.1) | [README 0.1](docs/versions/README.0.1.md) | 两级 U-Net 多视图教师蒸馏；LSUI 原尺寸 `E1-detail` 达 `23.1661 dB` |
