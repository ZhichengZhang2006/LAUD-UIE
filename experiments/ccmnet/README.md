# CCM-Net 服务器复现

对应 [Hong 等，Optics and Lasers in Engineering 184, 108590](https://doi.org/10.1016/j.optlaseng.2024.108590) 图 2–5、式 (1)–(13) 及第 4.1 节。代码为独立实现。使用 HVI 中的 Python 3.10.20、torch 2.4.0+cu121、torchvision 0.19.0+cu121 和 scikit-image 0.25.2。PyArrow 18.1.0 单独装在 deps 中，仅用于数据准备。

## 查看进度和结果

```bash
tail -5 train.log && tmux ls
cat formal/R90/summary.json
```

第二条命令仅在训练和评测结束后可用。训练以步数计，日志中的各项损失是上次输出至当前步的均值。第 50 步及后续每 500 步原子替换 formal/last.pt，保留模型、Adam 状态、步数和清单哈希。每轮用种子 42 加轮号生成确定的样本排列，中断恢复时跳过已训练的批次。训练结束后一次性计算 R90，不按测试分数选权重。formal/R90 保存增强图、per_image.json 和 summary.json。

## 运行

在服务器工作目录中执行。已有缓存时可以跳过准备步骤。已有 tmux 训练会话时请勿重复启动。

```bash
export LAUD_ROOT="$PWD"
export UIEB_ROOT="$PWD/Dataset/UIEB"
export VGG19_WEIGHTS="$HOME/pre_trained_VGG/vgg19-dcbb9e9d.pth"
cd experiments/ccmnet
python test_ccm.py -v
python prepare.py uieb
python fetch.py
PYTHONPATH=deps python prepare.py synthetic
nvidia-smi
tmux new-session -d -s ccmnet_s42 'CUDA_VISIBLE_DEVICES=0 bash run.sh > pipeline.log 2>&1'
```

同一启动命令可从已有 formal/last.pt 恢复。另行推理用 `python evaluate.py formal/last.pt --input /path/to/image.png --out predictions`，保留原分辨率。初始流程检查命令为 `python train.py --smoke --out smoke --steps 12`，续训为 `python train.py --smoke --out smoke --steps 14 --resume`，评测为 `python evaluate.py smoke/last.pt --smoke --out smoke/images`。这些结果仅用于检查程序。

## 论文设置与复现选择

- 4 个独立的红蓝补偿模块。三个编码阶段宽度 48、96、256，每阶段 3 组 Basic 和 GLCA。瓶颈两分支相加，解码器按图 2 使用三个加法跳连。模型共 364,914 个参数。参数量与表 8 取三位小数一致，无法据此唯一确定结构。
- 论文未指定的部分采用 GLCA 压缩比 32、后两段首个深度卷积步幅 2、瓶颈 32 通道、解码中间宽度 192/128/64 以及双线性上采样。MFA 先逐像素做通道 LayerNorm，再投影到 32 通道并对齐到第二层空间尺寸，满足式 (5) 的 HW/4 个位置。式 (6) 取位置数的平方根作缩放系数，融合后缩回第三层尺寸。输出为 3×3 卷积，评测时裁剪至 [0,1]。
- Adam，学习率 0.0001，batch 16，20,000 步共 100 轮。训练和 R90 统一以 INTER_AREA 缩放为 256×256，未使用额外增强。该分辨率和随机种子为复现选择。浮点计算允许 TF32。
- 式 (10) 印刷公式未写绝对值，遵照文字采用平均绝对误差。按式 (12) 使用灰度、11×11 高斯窗、常数 0.02 和 0.03。式 (13) 采用冻结的 ImageNet VGG-19，输入按 ImageNet 归一化，取 features 的 0 起始索引 1/6/11/20/29，权重 1/32、1/16、1/8、1/4、1。对比项逐层按批次平均距离求比值，分母加 1e-7。三项直接相加。
- UIEB 原有 train/val/test 共 890 对按文件名配对并重新随机划分，跳过输入或参考图跨集合像素哈希重复的划分。该实验清单独立于 LAUD 项目的 712/89/89 划分，不宜直接与项目旧分数比较。
- 合成图来自 [UWCNN 原项目](https://li-chongyi.github.io/proj_underwater_image_synthesis.html) 的[第三方镜像](https://huggingface.co/datasets/zkawfanx/UWCNN)，限非商业研究。版本 baea38b3149d98253b1bac903abc0f0943f554c6。镜像没有显式水体标签，按连续的 10 组、每组 1,449 对推定类别。每组选择一个错开的分片，在组内有效行随机抽 240 对。先验证分片 SHA-256 和配对文件名。conditioning_image 为输入，image 为参考。清单位于 uieb800.json、synthetic2400.json、r90.json。论文未给出原始样本编号，不能保证抽样与作者一致。
- R90 按每张 8 位 RGB 图计算 MSE、PSNR 和高斯窗 SSIM 后取均值。训练损失中的灰度 SSIM 与此处的评测 SSIM 分开计算。论文表 9 提供的对照为 MSE 342.446、PSNR 23.9988 dB、SSIM 0.9364。该次复现范围为主模型训练和有参考 R90 评测。
