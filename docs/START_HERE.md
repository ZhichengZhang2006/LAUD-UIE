# LAUD-UIE：给首次接手者的项目地图

**先看这里，再选版本。** 本仓库研究水下图像增强，存在三条连续但不同的实现路线。`0.1` 是小型 U-Net 和单教师蒸馏；`1.0` 引入 MambaCue 特征主干；`2.2` 在 Mamba 主干上研究恢复头及训练约束。后续版本并不自动证明前一版的候选模块有效。

| 版本 | 固定代码快照 | 当前说明 | 主要源码 | 环境 | 最重要的实测结论 |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 标签 [`0.1`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/0.1) | [README 0.1](versions/README.0.1.md) | [`luad_uie/`](../luad_uie/) 基础模型、训练器与 `scripts/train.py` | CDF_FFT；无需 `mamba_ssm` | LSUI 单种子 E2 比同宽 E0 高 0.094 dB，但弱于三种 E1 单视图 |
| 1.0 | 标签 [`1.0`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/1.0)；维护分支 [`release/1.0`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/release/1.0) | [README 1.0](versions/README.1.0.md) | `luad_uie/models/backbone_fusion.py`、`luad_uie/scripts/train_backbone_fusion.py` | HVI；需 `mamba_ssm` 和主干权重 | 五个 100 轮 LSUI 对照中 Free 的验证 PSNR/SSIM 最高 |
| 2.2 | 标签 [`2.2`](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/2.2) 为发布时快照；当前完成版在 `main` | [README 2.2](versions/README.2.2.md)、[最终实验报告](../reports/LAUD_UIE_2.2_FINAL_EXPERIMENT_REPORT_2026-12-09.md) | [`laud_v22/`](../laud_v22/) | HVI；需 `mamba_ssm` 与原指标资源 | AFF 只在部分域优于 M0；三个候选研究模块未证实独立稳定收益 |
| 3.0 / 3.1 | 当前分支 `main`（[仓库首页](../README.md)） | [`laud_v3/README.md`](../laud_v3/README.md)、[2026-12-10 综合报告](../reports/LAUD_UIE_COMPREHENSIVE_REPORT_2026-12-10.md) | [`laud_v3/`](../laud_v3/) | 纯 PyTorch 2.6+ CUDA（无需 `mamba_ssm`） | `v3.0` UIEB 测试 `24.3113 / 0.92164`（E70）、`24.3665 / 0.92222`（E60），`10.65 GFLOPs` / `6.81 ms`；`v3.1` 升级 `GC-PhyRefHead` 与 `LE-AxialAttn`（`1.9058M`, `10.72 GFLOPs`, `6.93 ms`），已过 `12/12` 单测 |

## 版本与文件的关系

- `main` 保存**完整代码历史和最新文档**，不是三个模型共享的一套单一训练入口。切到标签可得到当时的源码。标签保持不可变；报告日期可能晚于标签日期，此时以 `main` 中同版本 README 与最终报告为准。
- `luad_uie/` 是 0.1 原型及 1.0 主干融合的源包；各训练脚本和配置对应不同实验，不能把 0.1 的指标拿来与 2.2 直接比较。
- `laud_v22/` 是 2.2 独立训练、数据、指标和评测实现。正式组 M0 与 AFF 均**不启用** ASPR、COC、PICD；六组消融才测试 A/B/C。
- `configs/` 有通用示例及 LSUI 历史配置。`*_LSUI.yaml` 与 `LSUI_teacher.yaml` 由保存的历史生成脚本重建，服务器原文件未能可靠回传，因此不要把它们的字节级一致性当作已审计事实。配置中的权重和清单路径需与本机实际文件匹配。
- `legacy/` 包含历史阶段脚本：[`legacy/early_e_series/`](../legacy/early_e_series/)、[`legacy/v1_scripts/`](../legacy/v1_scripts/)（早期 v0.1/v1.0 运行与审查脚本）及 [`legacy/validation_logs/`](../legacy/validation_logs/)；其中部分脚本保留旧服务器路径，仅作追溯，当前运行以各版本 README 的入口为准。
- `reports/` 直接保留最新与核心实验报告及机器可读 JSON；早期 2026-11 阶段报告与诊断已统一归档至 [`reports/archive_v01_v10/`](../reports/archive_v01_v10/)。[历史总览](archive/LAUD-UIE_实验版本与结果总览.md)、[早期设计稿](archive/LUAD_UIE.md) 与 [验证记录](archive/VALIDATION.md) 已归档至 [`docs/archive/`](archive/)。

## 实验资产与复核

GitHub 只上传源码、配置和小型结果文件。图像数据、训练日志与 checkpoint 因体积和数据管理原因保存在 `school-gpu2:/home/user/`：0.1 的 E 系列在 `/home/user/luad_uie_prototype_20261031/`，1.0 主干融合在 `/home/user/luad_fusion_1_0/`，2.2 在 `/home/user/laud_v22_20261125/`。远端目录是结果来源，不保证标签检出后无需数据准备就能复现。

比较模型时先核对**训练/验证/测试清单、尺寸、权重来源、选模规则、指标实现、随机种子**。2.2 正式测试的机器可读汇总是 [M0](../reports/LAUD_UIE_2.2_formal_M0_s42_summary.json) 和 [AFF](../reports/LAUD_UIE_2.2_formal_AFF_s42_summary.json)。历史 MambaCue 指标仅采用用户给定工作簿的[仓库快照](../reports/mambacue_workbook_reference.json)，不可用 2.2 的新协议重新训练或测试后替换它。现有多数结果只有 seed 42；候选创新点与工程实现必须分别陈述。

## 首次阅读顺序

1. 读本页并选择一个版本；读该版本 README 的模块方案和结论。
2. 阅读其主要训练脚本及相应配置；查阅被 README 引用的报告和原始 JSON。
3. 若要继续实验，先确认数据清单及 checkpoint 所在目录，再遵守服务器 `/home/user/` 存储约定和 GPU 选择要求。
