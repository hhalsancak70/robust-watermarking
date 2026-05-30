# Robust Watermarking with Perceptual Masking and Attack Benchmarks

## 1. Project Aim

This project compares three image watermarking methods — a DCT spread-spectrum baseline,
a DWT baseline, and the proposed Multi-Band Perceptual Watermarking (MBPW) method —
across a set of standard image attacks. Robustness is measured via Bit Error Rate (BER)
and a binary detection rule. Imperceptibility is measured via PSNR and SSIM.

## 2. Dataset

The Kodak24 benchmark dataset (24 full-colour PNG images, 768×512 or 512×768).

Place the images at:

```
data/kodak/
├── kodim01.png
├── kodim02.png
└── ... (up to kodim24.png)
```

## 3. Methods

| ID   | Name                            | Domain     | Perceptual mask |
|------|---------------------------------|------------|-----------------|
| DCT  | DCT Spread-Spectrum             | 8×8 blocks | No              |
| DWT  | Simple DWT (Haar, 2-level)      | LH2 + HL2  | No              |
| MBPW | Multi-Band Perceptual (proposed)| LH2 + HL2  | Yes (λ control) |

**Embedding formula:**
- DCT/DWT: `C' = C + α · bit`
- MBPW:    `C' = C + α · M(λ) · bit`  where `M(λ) = 1 + λ·(M_norm − 1)`

Setting `λ = 0` in MBPW degenerates to uniform DWT embedding (ablation case).

## 4. Semi-Blind / Original-Assisted Extraction

> **Important for coursework reproducibility:**
> All three methods use **original-assisted (semi-blind) extraction**.
> During extraction, the original unwatermarked image is available alongside
> the (possibly attacked) watermarked image. The embedded bits are estimated
> from the difference between the attacked and original domain coefficients.
>
> This is standard for non-blind benchmarks and ensures stable, reproducible BER
> measurements that do not depend on a statistical detector threshold.

## 5. Attacks

| Attack  | Levels                          |
|---------|---------------------------------|
| None    | —                               |
| JPEG    | QF = 90, 70, 50, 30, 10        |
| AWGN    | σ = 1, 3, 5, 10                |
| Blur    | kernel = 3×3, 5×5              |
| Resize  | scale = 0.75×, 0.50×           |

## 6. Metrics

| Metric    | Formula / Rule                        |
|-----------|---------------------------------------|
| PSNR      | Peak Signal-to-Noise Ratio (dB)      |
| SSIM      | Structural Similarity Index          |
| BER       | Fraction of incorrectly decoded bits  |
| Detection | 1 if BER < 0.15, else 0              |

## 7. Installation

```bash
cd ~/Projects/robust-watermarking
pip install -r requirements.txt
```

Python 3.9+ recommended.

## 8. Running the Experiments

```bash
python src/run_experiments.py
```

To limit to the first 5 images (for faster testing), open `src/run_experiments.py`
and set:

```python
MAX_IMAGES = 5
```

## 9. Output Files

```
results/
├── tables/
│   ├── imperceptibility_results.csv   # per-image PSNR + SSIM
│   ├── attack_results.csv             # per-image BER + detection
│   ├── summary_imperceptibility.csv   # average PSNR/SSIM per config
│   └── summary_attacks.csv           # average BER/detection per config+attack
├── figures/
│   ├── psnr_comparison.png
│   ├── ssim_comparison.png
│   ├── jpeg_ber_curve.png
│   ├── jpeg_detection_curve.png
│   ├── attack_ber_comparison.png
│   ├── alpha_tradeoff.png
│   └── mbpw_ablation_lambda.png
└── images/
    └── kodimXX_<method>_grid.png      # 4-panel visual grids
```

## 10. Files to Send for IEEE Report

Send all four CSV files from `results/tables/` and all seven PNG files from
`results/figures/` plus at least three grid images from `results/images/`.
