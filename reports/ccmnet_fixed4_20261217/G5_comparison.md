# CCM-Net and the G5 main model

## Paired tests

G5 paired scores are from the [A100 archive](https://github.com/ZhichengZhang2006/LAUD-UIE/tree/40fabe91833d89cc02adb34dc80d82202c81e060/reports/hvi_study_20261216).
CCM-Net and historical WA (fixed4) used the local RTX 4060 Laptop GPU. LSUI was excluded.

| Test | Images | Model | Source | Epoch | PSNR | SSIM | LPIPS | MSE_255 |
|---|---:|---|---|---:|---:|---:|---:|---:|
| UIEB | 89 | G5 (A100) | UIEB | 80 | 24.4377 | 0.92240 | 0.11887 | 402.84 |
| UIEB | 89 | CCM-Net | UIEB | 150 | 21.7462 | 0.88110 | 0.15048 | 663.55 |
| UIEB | 89 | WA (fixed4) | UIEB | 60 | 24.6292 | 0.92380 | 0.12041 | 388.89 |
| UFO-120 | 120 | G5 (A100) | UFO-120 | 100 | 28.4768 | 0.88392 | 0.17655 | 125.03 |
| UFO-120 | 120 | CCM-Net | UFO-120 | 90 | 24.1832 | 0.77369 | 0.22890 | 277.70 |
| UFO-120 | 120 | WA (fixed4) | UFO-120 | 100 | 28.4013 | 0.88319 | 0.17746 | 120.61 |
| EUVP-s | 219 | G5 (A100) | EUVP-s | 70 | 29.1717 | 0.90948 | 0.16583 | 91.92 |
| EUVP-s | 219 | CCM-Net | EUVP-s | 80 | 25.7052 | 0.83550 | 0.20168 | 189.60 |
| EUVP-s | 219 | WA (fixed4) | EUVP-s | 80 | 29.2823 | 0.91031 | 0.16399 | 90.58 |
| EUVP-d | 555 | G5 (A100) | EUVP-d | 40 | 22.8551 | 0.91554 | 0.24187 | 516.41 |
| EUVP-d | 555 | CCM-Net | EUVP-d | 45 | 21.3187 | 0.88314 | 0.31049 | 642.40 |
| EUVP-d | 555 | WA (fixed4) | EUVP-d | 40 | 22.8197 | 0.91442 | 0.24316 | 530.32 |

## No-reference tests · 2026-12-18

All five metrics were recomputed locally for all methods on the same RTX 4060 Laptop GPU.
G5 uses the frozen BA-HVI+Full-Lab weights. Small changes from the original A100 scores are retained.
Lower NIQE is better. Each column is averaged over images separately. See the [full comparison and protocol](nr5/README.md).

| Test | Images | Model | Source | Epoch | UIQM ↑ | UCIQE ↑ | NIQE ↓ | MUSIQ ↑ | Entropy ↑ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| C60 | 60 | CCM-Net | UIEB | 150 | 43.10097 | 0.38873 | 5.94917 | 41.53610 | 7.23445 |
| C60 | 60 | G5 | UIEB | 80 | 43.87600 | 0.39113 | 5.73490 | 42.39141 | 7.33375 |
| C60 | 60 | WA (fixed4) | UIEB | 60 | 44.48282 | 0.38755 | 5.87181 | 42.24426 | 7.34682 |
| U45 | 45 | CCM-Net | UIEB | 150 | 41.90027 | 0.41359 | 4.07531 | 48.56970 | 7.59870 |
| U45 | 45 | G5 | UIEB | 80 | 42.69797 | 0.42397 | 4.21746 | 47.69674 | 7.58578 |
| U45 | 45 | WA (fixed4) | UIEB | 60 | 42.98952 | 0.42423 | 4.38019 | 47.64310 | 7.57301 |
| EUVP | 330 | CCM-Net | EUVP-s | 80 | 42.09133 | 0.32781 | 6.43798 | 50.46794 | 6.61739 |
| EUVP | 330 | G5 | EUVP-s | 70 | 41.47910 | 0.31274 | 6.07399 | 46.57215 | 6.50661 |
| EUVP | 330 | WA (fixed4) | EUVP-s | 80 | 41.49231 | 0.31635 | 6.04931 | 47.05680 | 6.50647 |
