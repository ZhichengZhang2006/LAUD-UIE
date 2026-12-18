# CCM-Net · LSUI and five-domain results

LSUI was trained independently from scratch with 3,390 training, 425 validation and 428 test pairs.
The final EMA was selected from epochs 40, 50 and 60 by validation only.
G5 uses the archived A100 results. CCM-Net and historical WA (fixed4) use the local RTX 4060 Laptop GPU.
The 95% paired intervals compare CCM-Net minus WA, with 10,000 image resamples, seed 42.
MSE_255 is the mean squared RGB error on the 0–255 scale, before PNG rounding. Lower is better. Each image is scored separately and the scores are averaged.

Macro weights the five domains equally. Image-weighted scores use all 1,411 test pairs.
The original four-domain archive and three no-reference sets are unchanged.

| Test | Images | Model | Epoch | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | MSE_255 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UIEB | 89 | G5 (A100) | 80 | 24.43771 | 0.92240 | 0.11887 | 402.84 |
| UIEB | 89 | CCM-Net | 150 | 21.74621 | 0.88110 | 0.15048 | 663.55 |
| UIEB | 89 | WA (fixed4) | 60 | 24.62920 | 0.92380 | 0.12041 | 388.89 |
| UFO-120 | 120 | G5 (A100) | 100 | 28.47682 | 0.88392 | 0.17655 | 125.03 |
| UFO-120 | 120 | CCM-Net | 90 | 24.18319 | 0.77369 | 0.22890 | 277.70 |
| UFO-120 | 120 | WA (fixed4) | 100 | 28.40132 | 0.88319 | 0.17746 | 120.61 |
| EUVP-s | 219 | G5 (A100) | 70 | 29.17166 | 0.90948 | 0.16583 | 91.92 |
| EUVP-s | 219 | CCM-Net | 80 | 25.70524 | 0.83550 | 0.20168 | 189.60 |
| EUVP-s | 219 | WA (fixed4) | 80 | 29.28227 | 0.91031 | 0.16399 | 90.58 |
| EUVP-d | 555 | G5 (A100) | 40 | 22.85515 | 0.91554 | 0.24187 | 516.41 |
| EUVP-d | 555 | CCM-Net | 45 | 21.31871 | 0.88314 | 0.31049 | 642.40 |
| EUVP-d | 555 | WA (fixed4) | 40 | 22.81971 | 0.91442 | 0.24316 | 530.32 |
| LSUI | 428 | G5 (A100) | 60 | 29.68362 | 0.93177 | 0.13471 | 120.09 |
| LSUI | 428 | CCM-Net | 60 | 25.07265 | 0.88736 | 0.18488 | 262.13 |
| LSUI | 428 | WA (fixed4) | 60 | 29.48827 | 0.93118 | 0.13676 | 120.23 |
| macro | 1411 | G5 (A100) | — | 26.92499 | 0.91263 | 0.16757 | 251.26 |
| image_weighted | 1411 | G5 (A100) | — | 26.48474 | 0.91727 | 0.18425 | 289.86 |
| macro | 1411 | CCM-Net | — | 23.60520 | 0.85216 | 0.21529 | 407.08 |
| image_weighted | 1411 | CCM-Net | — | 23.40880 | 0.86759 | 0.23847 | 427.09 |
| macro | 1411 | WA (fixed4) | — | 26.92415 | 0.91258 | 0.16836 | 250.12 |
| image_weighted | 1411 | WA (fixed4) | — | 26.43437 | 0.91680 | 0.18527 | 293.91 |
