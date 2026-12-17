# CCM-Net under the LAUD-UIE independent training protocol

Four fresh runs. LSUI is excluded. WA denotes WaveAxial-UIE, evaluated on the same machine.
The archive contains the validation-selected CCM-Net weights, training and validation histories,
per-image scores, paired confidence intervals, configuration and checkpoint digests.
See experiments/ccmnet/fixed4/README.md in the repository for the protocol and loading instructions.

| Source | Selected epoch | Validation PSNR | Validation SSIM | Validation LPIPS |
|---|---:|---:|---:|---:|
| UIEB | 150 | 21.8183 | 0.88013 | 0.14152 |
| UFO-120 | 90 | 24.3697 | 0.78377 | 0.22800 |
| EUVP-s | 80 | 25.6329 | 0.83787 | 0.19778 |
| EUVP-d | 45 | 20.9950 | 0.87887 | 0.31529 |

| Test | Model | N | PSNR (dB) | SSIM | LPIPS | UIQM | UCIQE | Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UIEB | CCM | 89 | 21.74621 | 0.88110 | 0.15048 | — | — | — |
| UIEB | WA | 89 | 24.62920 | 0.92380 | 0.12041 | — | — | — |
| C60 | CCM | 60 | — | — | — | 43.10097 | 0.38873 | 7.23445 |
| C60 | WA | 60 | — | — | — | 44.48282 | 0.38755 | 7.34682 |
| U45 | CCM | 45 | — | — | — | 41.90027 | 0.41359 | 7.59870 |
| U45 | WA | 45 | — | — | — | 42.98952 | 0.42423 | 7.57301 |
| UFO-120 | CCM | 120 | 24.18319 | 0.77369 | 0.22890 | — | — | — |
| UFO-120 | WA | 120 | 28.40132 | 0.88319 | 0.17746 | — | — | — |
| EUVP-s | CCM | 219 | 25.70524 | 0.83550 | 0.20168 | 43.99988 | 0.41577 | — |
| EUVP-s | WA | 219 | 29.28227 | 0.91031 | 0.16399 | 43.26212 | 0.40031 | — |
| EUVP | CCM | 330 | — | — | — | 42.09133 | 0.32781 | 6.61739 |
| EUVP | WA | 330 | — | — | — | 41.49231 | 0.31635 | 6.50647 |
| EUVP-d | CCM | 555 | 21.31871 | 0.88314 | 0.31049 | 40.82572 | 0.40949 | — |
| EUVP-d | WA | 555 | 22.81971 | 0.91442 | 0.24316 | 45.05566 | 0.34105 | — |
| EUVP-d-unique | CCM | 554 | 21.31189 | 0.88308 | 0.31051 | 40.82253 | 0.40966 | — |
| EUVP-d-unique | WA | 554 | 22.81569 | 0.91438 | 0.24304 | 45.06082 | 0.34115 | — |

EUVP-d-unique is a sensitivity check after removing repeated input/target SHA-256 pairs.
The primary EUVP-d test uses all manifest entries. The no-reference tests use frozen weights.
Intervals describe image sampling for this single seed. They do not measure run-to-run variance.
