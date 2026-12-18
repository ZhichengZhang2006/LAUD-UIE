# DSW-Net · LAUD-UIE v3.0 · seed 42

本包为项目五个有参考域各自从零训练并由验证集选出的 EMA 权重。作者仓库提供网络代码。本包的五个 .pt 均由本次实验生成，未使用作者预训练的 DSW-Net 权重。C60 和 U45 用 UIEB.pt，EUVP 无参考集用 EUVP-s.pt。reports/dswnet_fixed5_20261215/weights.json 记录轮次、SHA-256 及各测试集首图的原生 FFT 抽查。summary.csv 中 DSW 为本模型，WA 为按相同协议评测的 WaveAxial-UIE。

在包含 torch、pytorch-wavelets 1.3.0、PyWavelets 1.8.0、six、numpy、Pillow 的环境中，从解压后的根目录运行以下命令。prepare.py 会验证上游两个模块的 SHA-256。输出为 256 × 256 RGB PNG。若设备不支持 cuFFT，可给 infer.py 加 --device cpu。

```bash
git clone https://github.com/ssssh-cv/DSWNet.git DSWNet
git -C DSWNet checkout 5b1116a46ba836f051e91296bb3026e82212b6af
python experiments/dswnet/prepare.py DSWNet modules
python experiments/dswnet/infer.py weights/dswnet/UIEB.pt input.jpg enhanced.png --modules modules
```

权重保存在检查点的 weights 键中。正式评测基于量化前的浮点输出，无法直接从 PNG 无损还原分数。
