"""
metrics.py
----------
PSNR, SSIM, BER, and Detection Rate computation.
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn


DETECTION_THRESHOLD = 0.15  # BER < 0.15 → watermark detected


def compute_psnr(original_bgr: np.ndarray, watermarked_bgr: np.ndarray) -> float:
    """PSNR between two BGR uint8 images (higher is better, >30 dB is imperceptible)."""
    return float(psnr_fn(original_bgr, watermarked_bgr, data_range=255))


def compute_ssim(original_bgr: np.ndarray, watermarked_bgr: np.ndarray) -> float:
    """Mean SSIM across RGB channels (higher is better, >0.95 is imperceptible)."""
    scores = []
    for c in range(3):
        s = ssim_fn(original_bgr[:, :, c], watermarked_bgr[:, :, c], data_range=255)
        scores.append(s)
    return float(np.mean(scores))


def compute_ber(original_wm: np.ndarray, extracted_wm: np.ndarray) -> float:
    """
    Bit Error Rate between original and extracted watermark.

    Both arrays are {-1, +1}. BER = fraction of bits that differ.
    Lower is better (0.0 = perfect, 0.5 = random).
    """
    orig = np.sign(original_wm)
    ext  = np.sign(extracted_wm)
    n = min(len(orig), len(ext))
    errors = np.sum(orig[:n] != ext[:n])
    return float(errors / n)


def compute_detection(ber: float) -> int:
    """
    Binary detection decision.

    Returns 1 if BER < DETECTION_THRESHOLD, else 0.
    """
    return 1 if ber < DETECTION_THRESHOLD else 0
