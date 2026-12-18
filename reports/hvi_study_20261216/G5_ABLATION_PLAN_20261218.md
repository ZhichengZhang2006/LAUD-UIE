# LAUD-UIE · 主模型 `G5_BA-HVI+Full-Lab` 论文消融实验设计方案

- **编写日期**：2026-12-18
- **主模型定稿**：`G5_BA-HVI+Full-Lab`（预设 `v3.0-bahvi-full`，`1.8761M` 参数，`10.831 GFLOPs`，RTX 4060 CUDAGraph `6.42 ms` / A100 `4.60 ms`）
- **设计目标**：围绕论文核心创新点（**后向散射锚定 HVI + 全链路多尺度小波引导 + 光学先验闭环物理头**）构建**100% 同硬件、同协议、无断层**的完整消融证据链，直接对应论文 Ablation Study 章节的 3 张主表。

---

## 一、统一实验协议与公平性铁律

为彻底杜绝跨硬件基准不一致问题（严禁将早期本地 RTX 4060 的 `reports/ablation_v30/` 与 A100 的 `G5` 消融混排），本方案**全部消融实验均在统一环境与超参数下执行**：

| 协议项 | 统一设定 |
| :--- | :--- |
| **计算平台** | Google Colab **NVIDIA A100-SXM4-40GB**（CUDA 13.0，PyTorch `2.14.1+cu130`，BF16 AMP + CUDAGraph） |
| **主消融数据集** | 官方 `UIEB`（`712` 训练 / `89` 验证 / `89` 测试，`manifests_v3/hashes/UIEB.sha256` 100% 校验一致） |
| **输入与增强** | `256×256` PIL 双线性缩放 + 无损 D4 八重对称增强（训练/测试视野零失配） |
| **训练超参数** | `150 epochs`，`bs=4`，`grad_accum=2`（等效 batch=8），`AdamW (lr=3e-4, betas=(0.9, 0.99), wd=1e-4)`，CosineAnnealingLR，`EMA=0.998`，`eval_every=10`，`seed=42` |
| **默认主损失（`trio-lab`）** | `1.0 × Charbonnier + 0.25 × (1 - SSIM) + 0.02 × Lab + 0.025 × LPIPS`（epoch 20 起 20 轮线性爬坡） |
| **评测指标** | 有参考 FP32 `batch=1`：`PSNR ↑ / SSIM ↑ / LPIPS ↓ / MSE_255 ↓`；效率：`Params / GFLOPs / Latency`；关键组附加 UIEB 困难退化子桶（`dark_22 / low_contrast_22 / red_att_22`）分析 |

---

## 二、已有同环境 A100 消融结果（无需重跑，直接复用）

以下 8 组已在同一台 Colab A100 上严格按上述协议跑完（归档于 [uieb_comparison.csv](uieb_comparison.csv) 与 [HVI_UPGRADE_EXPERIMENT_REPORT_20261216.md](HVI_UPGRADE_EXPERIMENT_REPORT_20261216.md)）：

| 编号 | 已有实验组 | 配置说明 | Ep | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MSE_255 ↓ | Params (M) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ✅1 | `R3_Control_v30_A100` | 原版 `v3.0`（固定 HVI，无 B/C1） | E80 | 24.2579 | 0.91810 | 0.11999 | 420.26 | 1.8727 |
| ✅2 | `G1_StdHVI` | CVPR 2025 可学习指数 $\alpha$ HVI（$\alpha_0=0.2$） | E50 | 24.0579 | 0.92002 | 0.12652 | 422.30 | 1.8727 |
| ✅3 | `G3_BA-HVI` | 仅方案 A：`BA-HVI`（未接入深层跳连与物理头） | E80 | 23.6658 | 0.91330 | 0.12435 | 461.08 | 1.8734 |
| ✅4 | `R2_FixedHVI+Full-Lab` | 固定 HVI + 方案 B（`HVI-WaveSkip`）+ C1（`PhyHead`） | E50 | 24.0830 | 0.91953 | 0.12563 | 419.32 | 1.8755 |
| ✅5 | `G4_BA-HVI+WaveSkip` | 方案 A + 方案 B（不含物理头 `BA-HVI` 条件） | E70 | 24.3963 | 0.92091 | 0.12051 | **402.19** | 1.8757 |
| ✅6 | **`G5_BA-HVI+Full-Lab`** | **完整主模型（方案 A + B + C1，`trio-lab`）** | **E80** | **24.4377** | **0.92240** | **0.11887** | 402.84 | **1.8761** |
| ✅7 | `G6_BA-HVI+Full-PHVI` | 完整 `G5` 结构，用极坐标损失 `PHVI` 替代 `Lab` | E70 | 24.2448 | 0.92005 | 0.11899 | 408.48 | 1.8761 |
| ✅8 | `R2_SBA-HVI+Full-Lab` | 用 $C^\infty$ 光滑麦克斯韦 `SBA-HVI` 替代 `BA-HVI` | E100 | 24.1586 | 0.92096 | 0.12017 | 405.48 | 1.8756 |

---

## 三、待补跑的 `G5` 消融实验完整清单（共 9 组核心 + 3 组可选扩展）

### 模块 A：`BA-HVI` 内部细粒度消融（3 组必跑，最高优先级）

> **目的**：直接回应审稿人对第一创新点 `BA-HVI` 的核心追问——“完全不用 HVI 表现如何？”、“`BA-HVI` 内部究竟是背散射锚定 $\hat{B}$ 起作用，还是逐像素双因子包络 $(\alpha(p), \beta(p))$ 起作用？”

| 代号 | 消融改动（基于 `G5`） | 关键代码开关 | 验证的科学问题 |
| :--- | :--- | :--- | :--- |
| **`A0_NoHVI`** | 完全移除 HVI，退化为纯 3 通道 RGB 输入（无门控 Stem / 无 HVI 跳连与物理头先验） | `hvi_mode='none'`, `use_gated_stem=False`, `use_hvi_wave_skip=False`, `use_hvi_phy_head=False` | 确立无 HVI 的最底层参考起点 |
| **`A1_NoBackscatterAnchor`** | 去掉背散射色度估计 $\hat{B}$（固定 $\hat{B}\equiv(1/3,1/3,1/3)$），保留逐像素双因子包络 $\alpha(p), \beta(p)$ 及全链路引导 | `use_backscatter_anchor=False` *(需新增轻量开关)* | 单独剥离并量化背散射锚定 $\hat{B}$ 的净贡献 |
| **`A2_NoDualEnvelope`** | 保留背散射锚定 $\hat{B}$ 及归一化比值 $q$，去掉逐像素包络网络（固定 $\alpha=1, \beta=1$） | `use_dual_envelope=False` *(需新增轻量开关)* | 单独剥离并量化逐像素双因子衰减包络的净贡献 |

*(可选细化 `A3_NoHFGate`：在 `G5` 基础上仅设 `use_hvi_hf_gate=False`，单独验证 `HVI-WaveSkip` 中高频边缘门控的贡献，现成支持无需改模型结构。)*

---

### 模块 B：`G5` 整体网络骨干模块消融（3 组必跑，高优先级）

> **目的**：在同 A100 环境下验证 `G5` 主干三大核心结构模块（双向轴向注意力、小波跳连、物理色彩修正头）各自的独立必要性，彻底替代早期 RTX 4060 的 `ablation_v30` 旧表。

| 代号 | 消融改动（基于 `G5`） | 关键代码开关（均已现成支持） | 验证的科学问题 |
| :--- | :--- | :--- | :--- |
| **`B1_NoAxialAttn`** | 移除中层双向轴向注意力（退化为纯卷积块） | `use_axial_attn=False` | 验证多尺度长程轴向建模对水下全局色偏校正的作用 |
| **`B2_NoWaveSkip`** | 移除 Haar 小波频域跳连（退化为普通跳连融合） | `use_wave_skip=False`, `use_hvi_wave_skip=False`, `use_hvi_hf_gate=False` | 验证小波高低频分离跳连的贡献 |
| **`B3_NoPhyRefHead`** | 移除输出端物理色彩修正头（改为直接空间残差输出） | `use_phy_head=False`, `use_hvi_phy_head=False` | 与已有 `G4` 配合，形成「无物理头 (`B3`) → 开环物理头 (`G4`) → BA-HVI 闭环物理头 (`G5`)」三阶完整递增链 |

---

### 模块 C：`G5` 损失函数消融（3 组推荐必跑，同 A100 闭环）

> **目的**：在完全相同的 `G5` 架构上逐项验证固定四项损失（`Charbonnier + SSIM + Lab + LPIPS`）每一项对保真度、色度与感知质量的独立作用。

| 代号 | 损失函数组合（基于 `G5`） | 对应 `--loss` 预设（均已现成支持） | 验证的科学问题 |
| :--- | :--- | :--- | :--- |
| **`C1_CharbOnly`** | 仅 `Charbonnier (1.0)` | `--loss pixel` | 像素重建基线 |
| **`C2_Charb_SSIM`** | `Charb (1.0) + SSIM (0.25)` | `--loss pair` | 验证结构相似度损失对结构与对比度的拉升 |
| **`C3_Charb_SSIM_Lab`** | `Charb (1.0) + SSIM (0.25) + Lab (0.02)`（无 `LPIPS`） | *(在 `trio-lab` 基础上设 `lpips_weight=0`)* | 验证 `Lab` 色度约束与 `LPIPS` 感知约束各自的独立贡献 |
| *(已有 ✅6)* | `Charb + SSIM + Lab + LPIPS`（完整 `G5`） | `--loss trio-lab` | 完整四项主损失（`24.4377 / 0.92240 / 0.11887`） |
| *(已有 ✅7)* | `Charb + SSIM + PHVI + LPIPS`（`G6`） | `--loss trio-phvi` | 对比极坐标色度损失与 `Lab` 色度损失（`24.2448 / 0.92005 / 0.11899`） |

---

### 模块 D（可选强加分项）：跨数据集 `UFO-120` 核心消融复验（2–3 组）

> **目的**：审稿人常质疑“只在 89 张 UIEB 上做消融样本量偏小”。在 `UFO-120`（120 测试对，100ep）上我们已有同环境 A100 的原版 `v3.0`（`28.2954 dB`）与 `G5`（`28.4768 dB`，净胜 `+0.1814 dB`），只需补跑 2–3 组核心对照即可在第二数据集上复现完整 HVI 因果链：
> - **`D1_UFO_StdHVI`**（CVPR 2025 `StdHVI` on `UFO-120`）
> - **`D2_UFO_FixedHVI_Full`**（固定 HVI + 方案 B + C1 on `UFO-120`）
> - **`D3_UFO_G4_WaveSkip`**（方案 A + B，无物理头条件 on `UFO-120`）

---

## 四、论文消融章节表格排版映射（直接对齐成稿）

完成上述补跑后，论文 `Ablation Study` 章节可直接排布为 **3 张清晰主表**：

### 论文表 A：HVI 色彩空间设计与全链路协同消融（主创新核心表）
1. `w/o HVI (Pure RGB)` — `A0` ⏳
2. `Fixed HVI (Original v3.0)` — `R3_Control_v30_A100` ✅ (`24.2579 / 0.91810 / 0.11999`)
3. `Learnable StdHVI (CVPR'25)` — `G1_StdHVI` ✅ (`24.0579 / 0.92002 / 0.12652`)
4. `Fixed HVI + Multi-Scale Guidance + PhyCond` — `R2_FixedHVI+Full-Lab` ✅ (`24.0830 / 0.91953 / 0.12563`)
5. `BA-HVI Only (Frontend Only)` — `G3_BA-HVI` ✅ (`23.6658 / 0.91330 / 0.12435`)
6. `BA-HVI w/o Backscatter Anchor (Envelope Only)` — `A1` ⏳
7. `BA-HVI w/o Dual Envelope (Anchor Only)` — `A2` ⏳
8. `SBA-HVI (Smooth Maxwell Variant) + Full` — `R2_SBA-HVI+Full-Lab` ✅ (`24.1586 / 0.92096 / 0.12017`)
9. `BA-HVI + GatedStem + HVI-WaveSkip (w/o PhyCond)` — `G4_BA-HVI+WaveSkip` ✅ (`24.3963 / 0.92091 / 0.12051`)
10. **`BA-HVI + Full Pipeline (Ours G5)`** — `G5_BA-HVI+Full-Lab` ✅ (**`24.4377 / 0.92240 / 0.11887`**)

### 论文表 B：`G5` 骨干组件有效性消融
1. `G5 w/o Axial Attention` — `B1` ⏳
2. `G5 w/o Wavelet Skip` — `B2` ⏳
3. `G5 w/o Physics Head` — `B3` ⏳
4. `G5 w/o HVI-Conditioned Physics Head` — `G4` ✅ (`24.3963 / 0.92091 / 0.12051`)
5. **`Full G5 (Ours)`** — `G5` ✅ (**`24.4377 / 0.92240 / 0.11887`**)

### 论文表 C：损失函数消融
1. `Charbonnier` — `C1` ⏳
2. `Charb + SSIM` — `C2` ⏳
3. `Charb + SSIM + Lab` — `C3` ⏳
4. `Charb + SSIM + PHVI + LPIPS` — `G6` ✅ (`24.2448 / 0.92005 / 0.11899`)
5. **`Charb + SSIM + Lab + LPIPS (Full G5)`** — `G5` ✅ (**`24.4377 / 0.92240 / 0.11887`**)

---

## 五、代码准备与 Colab A100 算力预算

### 1. 代码改动极小（向后 100% 兼容）
- `A0 / B1 / B2 / B3 / C1 / C2` 均已由现有 [model_v3.py](../../laud_v3/model_v3.py) 和 [train_v3.py](../../laud_v3/train_v3.py) 直接支持；
- 仅需做 2 处极轻量扩展（不改动现有权重任何参数名与初始化）：
  1. 在 `BackscatterAnchoredHVI` 与 `ModelV3Config` 中增加布尔开关 `ba_use_anchor: bool = True`（对应 `A1`）与 `ba_use_envelope: bool = True`（对应 `A2`），默认均为 `True`；
  2. 在 `train_v3.py` 增加 `--loss trio-lab-nolpips` 预设（对应 `C3`），并在 [run_hvi_experiments.py](../../laud_v3/run_hvi_experiments.py) 新增 `--stage g5-ablation` 一键断点续跑调度。

### 2. Colab A100 耗时与计算单元预估

| 执行阶段 | 包含组数 | 单组耗时（A100） | 预计总耗时 | 预计 Colab 计算单元 |
| :--- | :---: | :---: | :---: | :---: |
| **核心必跑（模块 A + B）** | 6 组（UIEB 150ep） | ~2.5 min | ~15–18 min | ~1.5–2.0 单元 |
| **推荐损失消融（模块 C）** | 3 组（UIEB 150ep） | ~2.5 min | ~8–9 min | ~0.8–1.0 单元 |
| **A + B + C 全部闭环** | **9 组** | — | **~25 min** | **~2.5–3.0 单元** |
| **可选跨域复验（模块 D）** | 3 组（UFO-120 100ep） | ~4.5 min | ~14 min | ~1.5 单元 |

### 3. 验收与产出标准
- 所有新增消融组的 `best.pt`、`summary.json`、`val_history.json` 自动落盘至 Google Drive `/content/drive/MyDrive/LAUD-UIE/hvi_study/ablation_g5/`；
- 自动生成合并汇总表 `g5_ablation_summary.csv`（含已有 8 组 + 新增 9 组，共 17 组同环境 A100 完整对照），并同步输出 UIEB 困难退化子桶对比与 LaTeX 论文三线表代码。
