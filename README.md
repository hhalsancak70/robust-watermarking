# Robust Image Watermarking with Perceptual Masking

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)]()
[![Dataset](https://img.shields.io/badge/Dataset-Kodak24-orange)](http://r0k.us/graphics/kodak/)

A research-grade benchmarking framework that compares three frequency-domain image watermarking schemes — **DCT Spread-Spectrum**, **DWT (Haar)**, and the proposed **Multi-Band Perceptual Watermarking (MBPW)** — under a comprehensive suite of image attacks. The project measures both robustness (BER, detection rate) and imperceptibility (PSNR, SSIM) across a wide range of embedding strengths and perceptual modulation factors.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Methods](#2-methods)
3. [Dataset](#3-dataset)
4. [Attacks](#4-attacks)
5. [Metrics](#5-metrics)
6. [Project Structure](#6-project-structure)
7. [Installation](#7-installation)
8. [Running Experiments](#8-running-experiments)
9. [Output Files](#9-output-files)
10. [Results](#10-results)
11. [Semi-Blind Extraction](#11-semi-blind-extraction)
12. [Configuration Reference](#12-configuration-reference)
13. [Citation](#13-citation)

---

## 1. Overview

Digital watermarking embeds an invisible payload into a host image to enable later ownership verification or content authentication. This project implements and compares three frequency-domain methods:

| Method | Contribution |
|--------|-------------|
| **DCT** | Block-based spread-spectrum baseline (8×8 DCT blocks) |
| **DWT** | Subband baseline (2-level Haar, LH2 + HL2 bands) |
| **MBPW** | **Proposed** — perceptual mask derived from local variance and Sobel edge strength, applied multiplicatively via a tunable λ parameter |

The key insight of **MBPW** is that regions with high texture or strong edges are perceptually less sensitive to distortion. The perceptual mask concentrates embedding energy in these regions, improving the robustness–imperceptibility trade-off compared to uniform embedding.

---

## 2. Methods

### 2.1 DCT Spread-Spectrum

The luminance channel is divided into non-overlapping 8×8 blocks. Watermark bits are spread across mid-frequency DCT coefficients using a pseudo-random index sequence seeded deterministically.

**Embedding:**
```
C' = C + α · bit
```

### 2.2 Simple DWT (Haar, 2-level)

A 2-level Haar DWT is applied to the luminance channel. Watermark bits are embedded uniformly into the LH2 and HL2 detail subbands.

**Embedding:**
```
C' = C + α · bit
```

### 2.3 Multi-Band Perceptual Watermarking — MBPW (Proposed)

Same DWT decomposition as above, but embedding strength is spatially modulated by a perceptual mask **M** computed per subband:

**Mask construction:**
1. **Local variance** — sliding-window variance over an 8×8 neighbourhood
2. **Edge strength** — Sobel magnitude of the normalized subband
3. Combined and normalized to **[0.5, 1.5]**

**Effective mask (λ-modulated):**
```
M_eff = 1 + λ · (M_norm − 1)
```

**Embedding:**
```
C' = C + α · M_eff · bit
```

Setting **λ = 0** reduces MBPW to uniform DWT embedding (ablation case). Higher λ values increasingly exploit the perceptual mask.

---

## 3. Dataset

The [**Kodak24**](http://r0k.us/graphics/kodak/) benchmark dataset (24 full-colour PNG images, 768×512 or 512×768 px) is used for all experiments.

Place the images at:

```
data/kodak/
├── kodim01.png
├── kodim02.png
├── ...
└── kodim24.png
```

> **Note:** The dataset is not included in this repository due to its size. Download it from the [Kodak Lossless True Color Image Suite](http://r0k.us/graphics/kodak/).

---

## 4. Attacks

A standard battery of signal-processing attacks is applied to each watermarked image before extraction:

| Attack | Parameter | Levels |
|--------|-----------|--------|
| **None** | — | Identity (baseline) |
| **JPEG recompression** | Quality factor | 90, 70, 50, 30, 10 |
| **AWGN** | Standard deviation σ | 1, 3, 5, 10 |
| **Gaussian blur** | Kernel size | 3×3, 5×5 |
| **Resize (down + up)** | Scale factor | 0.75×, 0.50× |

---

## 5. Metrics

| Metric | Definition | Notes |
|--------|------------|-------|
| **PSNR** | Peak Signal-to-Noise Ratio (dB) | Higher → less visible distortion |
| **SSIM** | Structural Similarity Index | Range [0, 1]; higher is better |
| **BER** | Fraction of incorrectly decoded bits | Lower → more robust |
| **Detection** | Binary decision: 1 if BER < 0.15, else 0 | Standard benchmark threshold |

---

## 6. Project Structure

```
robust-watermarking/
│
├── data/
│   └── kodak/               # Kodak24 images (not tracked by git)
│
├── src/
│   ├── run_experiments.py   # Main experiment runner
│   ├── methods_dct.py       # DCT spread-spectrum embed/extract
│   ├── methods_dwt.py       # Simple DWT embed/extract
│   ├── methods_mbpw.py      # Proposed MBPW embed/extract
│   ├── attacks.py           # Attack implementations and registry
│   ├── metrics.py           # PSNR, SSIM, BER, detection
│   ├── watermark_utils.py   # Shared utilities (watermark, indices, paths)
│   └── visualization.py     # All figure generation routines
│
├── results/
│   ├── tables/              # CSV result files (auto-generated)
│   ├── figures/             # PNG plots (auto-generated)
│   └── images/              # Visual comparison grids (auto-generated)
│
├── requirements.txt
└── README.md
```

---

## 7. Installation

**Prerequisites:** Python 3.9 or higher.

```bash
# Clone the repository
git clone https://github.com/hhalsancak70/robust-watermarking.git
cd robust-watermarking

# (Optional) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations |
| `opencv-python` | Image I/O, DCT, Sobel, JPEG codec |
| `Pillow` | Auxiliary image I/O |
| `PyWavelets` | 2-level Haar DWT |
| `scikit-image` | SSIM computation |
| `pandas` | Result aggregation and CSV export |
| `matplotlib` | Figure generation |
| `tqdm` | Progress bars |
| `scipy` | Local variance filtering |

---

## 8. Running Experiments

```bash
python src/run_experiments.py
```

The runner will:
1. Load all Kodak images from `data/kodak/`
2. Run imperceptibility measurements (PSNR / SSIM) for all method × α × λ configurations
3. Run attack experiments for all method × α × λ × attack combinations
4. Save four CSV tables and seven PNG figures
5. Save visual comparison grids for the first 3 images

### Fast-test mode

To limit the run to the first N images (useful for quick validation), open `src/run_experiments.py` and set:

```python
MAX_IMAGES = 5     # or any integer ≤ 24
```

### Configuration parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_IMAGES` | `None` | Number of Kodak images to process (`None` = all 24) |
| `ALPHA_VALUES` | `[2, 4, 6, 8]` | Embedding strength sweep |
| `LAMBDA_VALUES` | `[0.0, 0.5, 1.0, 1.5]` | MBPW perceptual modulation sweep |
| `N_GRID_IMAGES` | `3` | Number of images for which visual grids are saved |

---

## 9. Output Files

```
results/
├── tables/
│   ├── imperceptibility_results.csv   # Per-image PSNR + SSIM
│   ├── attack_results.csv             # Per-image BER + detection per attack
│   ├── summary_imperceptibility.csv   # Average PSNR/SSIM per method × α × λ
│   └── summary_attacks.csv            # Average BER/detection per method × α × λ × attack
│
├── figures/
│   ├── psnr_comparison.png            # Bar chart: average PSNR by method
│   ├── ssim_comparison.png            # Bar chart: average SSIM by method
│   ├── jpeg_ber_curve.png             # BER vs. JPEG quality factor curve
│   ├── jpeg_detection_curve.png       # Detection rate vs. JPEG quality factor
│   ├── attack_ber_comparison.png      # BER comparison across all attack types
│   ├── alpha_tradeoff.png             # Robustness–imperceptibility trade-off vs. α
│   └── mbpw_ablation_lambda.png       # MBPW ablation: BER vs. λ
│
└── images/
    └── kodimXX_<method>_grid.png      # 4-panel grid: original / watermarked / attacked / diff
```

---

## 10. Results

### Imperceptibility

All three methods achieve PSNR above 50 dB at the default embedding strengths, confirming that watermarks are visually imperceptible.

| Method | Avg. PSNR (dB) | Avg. SSIM |
|--------|:--------------:|:---------:|
| DCT    | ~51.8          | —         |
| DWT    | ~52.5          | —         |
| MBPW   | ~52.5          | —         |

![PSNR Comparison](results/figures/psnr_comparison.png)

### Robustness vs. JPEG Attack

MBPW consistently achieves a lower BER than the DCT baseline across all JPEG quality factors, and matches or exceeds simple DWT while maintaining better perceptual quality at high embedding strengths.

![BER vs JPEG Quality Factor](results/figures/jpeg_ber_curve.png)

![Detection Rate vs JPEG Quality Factor](results/figures/jpeg_detection_curve.png)

### Robustness Across Attack Types

![Attack BER Comparison](results/figures/attack_ber_comparison.png)

### Robustness–Imperceptibility Trade-off vs. α

![Alpha Trade-off](results/figures/alpha_tradeoff.png)

### MBPW Ablation: Effect of λ

![MBPW Lambda Ablation](results/figures/mbpw_ablation_lambda.png)

---

## 11. Semi-Blind Extraction

> All three methods use **original-assisted (semi-blind) extraction**.

During extraction the original, unmodified image is assumed to be available alongside the (possibly attacked) watermarked image. The embedded bits are estimated from the **difference** of domain coefficients between the attacked and original images:

```
# DCT / DWT
estimated_bit = sign( sum(C_attacked − C_original) )

# MBPW
estimated_bit = sign( sum( (C_attacked − C_original) / M_eff ) )
```

This approach is standard for non-blind robustness benchmarks and ensures stable, reproducible BER measurements that do not depend on a statistical detector threshold. The perceptual mask is divided out during extraction to compensate for the non-uniform embedding weights.

---

## 12. Configuration Reference

The following constants in `src/watermark_utils.py` control the watermark payload:

| Constant | Default | Description |
|----------|---------|-------------|
| `WATERMARK_LENGTH` | 512 | Number of bits in the watermark payload |
| `RANDOM_SEED` | 42 | Seed for reproducible index selection |

---

## 13. Citation

If you use this code or framework in academic work, please cite accordingly:

```bibtex
@misc{robust-watermarking-2026,
  title  = {Robust Image Watermarking with Perceptual Masking},
  author = {Hasan Halil Alsancak},
  year   = {2026},
  url    = {https://github.com/hhalsancak70/robust-watermarking}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
