# CCM-Net under the LAUD-UIE independent training protocol

Four independent runs exclude LSUI. WA denotes the historical fixed4 control.
The archive includes selected EMA weights, training and validation histories, per-image scores,
paired confidence intervals, configuration and checkpoint digests.
See experiments/ccmnet/fixed4/README.md for the protocol and loading instructions.

MSE_255 is the mean squared RGB error on the 0–255 scale, before PNG rounding. Lower is better. Each image is scored separately and the scores are averaged.

## Validation at the selected epoch

| Source | Selected epoch | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | MSE_255 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| UIEB | 150 | 21.81828 | 0.88013 | 0.14152 | 590.03 |
| UFO-120 | 90 | 24.36971 | 0.78377 | 0.22800 | 260.12 |
| EUVP-s | 80 | 25.63293 | 0.83787 | 0.19778 | 198.01 |
| EUVP-d | 45 | 20.99503 | 0.87887 | 0.31529 | 744.59 |

## Test results

| Test | Model | N | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | MSE_255 ↓ | UIQM ↑ | UCIQE ↑ | NIQE ↓ | MUSIQ ↑ | Entropy ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UIEB | CCM | 89 | 21.74621 | 0.88110 | 0.15048 | 663.55 | — | — | — | — | — |
| UIEB | WA | 89 | 24.62920 | 0.92380 | 0.12041 | 388.89 | — | — | — | — | — |
| C60 | CCM | 60 | — | — | — | — | 43.10097 | 0.38873 | 5.94917 | 41.53610 | 7.23445 |
| C60 | WA | 60 | — | — | — | — | 44.48282 | 0.38755 | 5.87181 | 42.24426 | 7.34682 |
| U45 | CCM | 45 | — | — | — | — | 41.90027 | 0.41359 | 4.07531 | 48.56970 | 7.59870 |
| U45 | WA | 45 | — | — | — | — | 42.98952 | 0.42423 | 4.38019 | 47.64310 | 7.57301 |
| UFO-120 | CCM | 120 | 24.18319 | 0.77369 | 0.22890 | 277.70 | — | — | — | — | — |
| UFO-120 | WA | 120 | 28.40132 | 0.88319 | 0.17746 | 120.61 | — | — | — | — | — |
| EUVP-s | CCM | 219 | 25.70524 | 0.83550 | 0.20168 | 189.60 | 43.99988 | 0.41577 | — | — | — |
| EUVP-s | WA | 219 | 29.28227 | 0.91031 | 0.16399 | 90.58 | 43.26212 | 0.40031 | — | — | — |
| EUVP | CCM | 330 | — | — | — | — | 42.09133 | 0.32781 | 6.43798 | 50.46794 | 6.61739 |
| EUVP | WA | 330 | — | — | — | — | 41.49231 | 0.31635 | 6.04931 | 47.05680 | 6.50647 |
| EUVP-d | CCM | 555 | 21.31871 | 0.88314 | 0.31049 | 642.40 | 40.82572 | 0.40949 | — | — | — |
| EUVP-d | WA | 555 | 22.81971 | 0.91442 | 0.24316 | 530.32 | 45.05566 | 0.34105 | — | — | — |
| EUVP-d-unique | CCM | 554 | 21.31189 | 0.88308 | 0.31051 | 643.20 | 40.82253 | 0.40966 | — | — | — |
| EUVP-d-unique | WA | 554 | 22.81569 | 0.91438 | 0.24304 | 530.91 | 45.06082 | 0.34115 | — | — | — |

[Four-metric comparison with G5](paired_comparison.csv)

The EUVP-d-unique sensitivity check uses 554 distinct input/target file pairs. The primary test uses 555.
Paired bootstrap intervals compare CCM-Net with historical WA (fixed4) and reflect image sampling for one seed.
The five-metric protocol applies to C60, U45 and EUVP. EUVP-s and EUVP-d retain their original paired tests.

## No-reference tests · 2026-12-18

All five metrics were recomputed locally for all methods on the same RTX 4060 Laptop GPU.
G5 uses the frozen BA-HVI+Full-Lab weights. Small changes from the original A100 scores are retained.
Lower NIQE is better. Each column is averaged over images separately. See the [full comparison and protocol](nr5/README.md).


[G5 versus CCM-Net](G5_comparison.md) · [All methods](nr5/summary.csv) · [Image scores](nr5/per_image.csv)
