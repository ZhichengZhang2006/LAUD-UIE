# LAUD-UIE 3.0 (`WaveAxial-UIE`)

`laud_v3/` 是面向高效与高画质水下图像增强（UIE）的新一代纯 PyTorch 原生实现，彻底移除 `mamba_ssm` 平台依赖，在消费级 GPU 与 Colab 上即可训练与高速推理（256×256 FP32 Batch=1：`1.8727M` 参数、`10.65 GFLOPs`、CUDAGraph 延迟 `6.81–7.57 ms` / `132–147 FPS`）。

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

# 3. UIEB 四组消融 / 单域训练（WA-Base, WA+Attn, WA+Attn+HVIWave, WA-Full）
python laud_v3/train_v3.py --domain UIEB --arm WA-Full \
  --manifest-dir manifests_v3 --output runs_v3/UIEB_wa/WA-Full \
  --epochs 150 --batch-size 4 --grad-accum 2 --lr 3e-4 --seed 42 --cudagraph

# 4. 独立 FP32 batch=1 测试评估
python laud_v3/eval_v3.py --checkpoint runs_v3/UIEB_wa/WA-Full/best.pt \
  --manifest manifests_v3/UIEB/test.csv --domain UIEB --output runs_v3/UIEB_wa/eval_WA-Full
```

Google Colab 一键训练与 Google Drive 持久化笔记本见 [`LAUD_UIE_3_0_Colab.ipynb`](LAUD_UIE_3_0_Colab.ipynb)。详细研究背景、实验数据对比与排名分析见 [`../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md`](../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md)。
