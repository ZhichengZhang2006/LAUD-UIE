# LAUD-UIE 3.0 / 3.1 (`WaveAxial-UIE`)

`laud_v3/` 是面向高效与高画质水下图像增强（UIE）的新一代纯 PyTorch 原生实现，彻底移除 `mamba_ssm` 平台依赖，在消费级 GPU 与 Colab 上即可训练与高速推理：
- **v3.0**：`1.8727M` 参数、`10.65 GFLOPs`、RTX 4060 CUDAGraph 单图 FP32 延迟 **`6.81–7.57 ms`（132–147 FPS）**；UIEB 正式测试 `E70` 达 **`PSNR 24.3113 / SSIM 0.92164 / LPIPS 0.11929 / MSE255 415.91`**，`E60` 达 **`24.3665 / 0.92222 / 0.12005 / 405.18`**。
- **v3.1（最新代码）**：针对 `v3.0` 测试误差诊断（`97.3%` 低频色偏、`j_phy` 与 `r_hf` 耦合、E60 后过拟合）升级 **`GC-PhyRefHead`**（`d4` 全局上下文 + `r_hf` 零均值解耦）、**`LE-AxialAttn`**（`3×3` `qkv_dw` + `DropPath`）、配对无模糊 **`CutMix`** 与 `L_photo / L_ll_color / L_r_lf` 监督，已通过 **`12/12` GPU 单元测试**（`1.9058M` 参数、`10.72 GFLOPs`、CUDAGraph `6.93 ms`）。

## 三个核心创新点

1. **无奇点极坐标 HVI 色彩-亮度解耦编码与正交 Haar 小波门控跳连**（[`model_v3.py`](model_v3.py)）：
   - `rgb_to_hvi_features` 零额外参数将 RGB 映射为 `[R, G, B, I, H, V]`，解耦照度与极坐标色度。
   - `HaarDownsample` 与 `WaveSkipFuse` 基于单分组卷积正交 2×2 Haar DWT 分离低频色偏 $LL$ 与高频纹理 $[LH, HL, HH]$，仅对 $LL$ 施加解码引导 FiLM 调制以滤除色偏并完整保留高频边缘。
2. **多尺度双向轴向-全局 2D 混合注意力主干**：
   - 高分辨率（256×256, 128×128）采用稠密 3×3 `DenseResBlock` + 方向条带卷积保边；
   - 中分辨率（64×64, 32×32）采用 `AxialAttnBlock`（PyTorch 原生融合 `F.scaled_dot_product_attention` 行+列并行注意）取代串行四向 1D Mamba 扫描；
   - 瓶颈层（16×16）采用 `Global2DAttnBlock` 实现全图空间块全连接交互。
3. **宽动态水下物理光学反演头与四指标对齐双域监督**（[`model_v3.py`](model_v3.py), [`losses_v3.py`](losses_v3.py)）：
   - `PhyRefHead`（FP32）扩展对角增益至 $[0.22, 4.48]$ 并联合跨通道光谱补偿矩阵与高分辨率细节残差，零初始化保证恒等起点。
   - 干净单域 D4 对称训练 + 精简双域损失（Charbonnier + MSE + SSIM + 2D FFT 频谱幅相 + Lab + 渐进式 VGG LPIPS）。

## 快速复现

```bash
# 1. 运行单元测试与效率基准
pytest laud_v3/tests_v3.py -v -s

# 2. 生成 SHA-256 防泄漏五域数据清单
python laud_v3/prepare_local_manifests.py --root Dataset --output manifests_v3

# 3. UIEB 四组消融 / 单域训练（WA-Base, WA+Attn, WA+Attn+HVIWave, WA-Full，v3.1 默认超参）
python laud_v3/train_v3.py --domain UIEB --arm WA-Full \
  --manifest-dir manifests_v3 --output runs_v3/UIEB_v31/WA-Full \
  --epochs 120 --batch-size 4 --grad-accum 2 --lr 2.5e-4 --weight-decay 1e-3 \
  --eval-every 5 --drop-path 0.10 --cutmix-prob 0.25 --seed 42 --cudagraph

# 4. 独立 FP32 batch=1 测试评估
python laud_v3/eval_v3.py --checkpoint runs_v3/UIEB_v31/WA-Full/best.pt \
  --manifest manifests_v3/UIEB/test.csv --domain UIEB --output runs_v3/UIEB_v31/eval_WA-Full
```

Google Colab 一键训练与 Google Drive 持久化笔记本见 [`LAUD_UIE_3_0_Colab.ipynb`](LAUD_UIE_3_0_Colab.ipynb)。详细研究背景、实验数据对比与排名分析见 [`../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md`](../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md)。
