# 实验索引

## G5 主模型

- [G5 与 DSW-Net 八组对比](../reports/dswnet_g5_20261218/README.md) · [G5 五域权重](../weights/g5_bahvi_full/)

## 历史 fixed4 实验

- [复现指南](v30_fixed4/README.md)与[固定四项权重](../weights/fixed4)
- [五个有参考集](../reports/fixed4_v30/paired_metrics/fixed4.csv)、[三个无参考集](../reports/fixed4_v30/nr.csv)、[UIEB 跨域直测](../reports/fixed4_v30/transfer_UIEB.csv)
- [逐图结果](../reports/fixed4_v30/paired_metrics/per_image.csv)与[训练历史](../reports/fixed4_v30/training)

## UIEB 消融

| 实验 | 主要记录 |
|---|---|
| 主模块逐步加入 | [报告与曲线](../reports/ablation_v30/消融实验分析报告.md) |
| 模块内部 | [重训及冻结权重分析](../reports/ablation_v30/internal/模块内部消融报告.md) |
| 去除 TV | [七项损失消融](../reports/ablation_v30/no_tv/七项损失消融报告.md) |
| 损失精简 | [初筛](../reports/ablation_v30/loss_study/损失函数精简与验证.md) · [三项与四项](../reports/ablation_v30/loss_refine/损失精简对照.md) |
| 固定与自适应 | [综合结果](../reports/ablation_v30/loss_ladder/综合结果.csv) · [逐轮权重](../reports/ablation_v30/loss_ladder/逐轮权重.csv) |

损失消融使用 v3.0 WA-Full。按项数递减，训练参数 `--loss` 可取 original、no-tv、six、five、trio-lab、trio、pair、pixel。通过 `--weighting fixed` 和 `--weighting adaptive` 切换加权方式，支持范围见 [train_v3.py](../laud_v3/train_v3.py)。不传损失参数时 v3.0 WA-Full 默认使用 no-tv，复现主实验请显式传入 trio-lab。

v30_internal、v30_loss、v30_no_tv 保留关键实验脚本，包含依赖历史运行目录的分析工具。原始模块实验基于提交 2965aaf。历史中间权重、原始服务器目录和临时传输脚本未随仓库发布。对照表中的本地运行路径仅用于追溯实验。

## 外部模型复现

- [CCM-Net 实现](ccmnet/README.md)与[对照表](../reports/ccmnet_laud_20261215/summary.csv)。CCM-Net 的训练划分与 LAUD 测试集有重叠。UIEB 的 89 对中有 79 对被标记为已见，仅 10 对属于未见子集。完整 UIEB 数值不能当作独立同划分基准。
- [DSW-Net 复现流程](dswnet/README.md)与[当前完成记录](../reports/dswnet_fixed5_20261215/summary.csv)。当前表覆盖 UIEB、C60、U45，其他训练域未列入结果。上游源码和第三方预训练权重需另行取得。
