"""
methods_mbpw.py
---------------
Proposed Method: Multi-Band Perceptual Watermarking (MBPW).

Embedding  : Y channel → 2-level Haar DWT → LH2 + HL2 subbands
             Perceptual mask M based on local variance + edge strength
             Mask normalized to [0.5, 1.5] then modulated by lambda:
               M_eff = 1 + lambda * (M_norm - 1)
             so lambda=0 → uniform embedding (same as simple DWT)
             C' = C + alpha * M_eff * bit

Extraction : SEMI-BLIND / ORIGINAL-ASSISTED
             delta = C_attacked - C_original
             estimated_bit = sign(sum(delta / M_eff))
             (divide by mask to undo perceptual weighting)
"""

import numpy as np
import cv2
import pywt
from scipy.ndimage import uniform_filter

from watermark_utils import get_watermark, get_random_indices, WATERMARK_LENGTH


def _apply_dwt2(Y: np.ndarray):
    return pywt.wavedec2(Y.astype(np.float64), wavelet='haar', level=2)


def _apply_idwt2(coeffs) -> np.ndarray:
    return pywt.waverec2(coeffs, wavelet='haar')


def _build_perceptual_mask(subband: np.ndarray, block_size: int = 8) -> np.ndarray:
    """
    Compute a perceptual mask for a wavelet subband.

    Two components:
    1. Local variance  — high in textured regions
    2. Edge strength   — high near edges (Sobel magnitude)

    Both are combined and normalized to [0, 1], then to [0.5, 1.5].
    """
    # Local variance via sliding window
    mean_sq = uniform_filter(subband ** 2, size=block_size)
    sq_mean = uniform_filter(subband,      size=block_size) ** 2
    local_var = np.maximum(mean_sq - sq_mean, 0)

    # Edge strength (Sobel on float subband scaled to uint8 range)
    s = subband - subband.min()
    mx = s.max()
    if mx > 0:
        s = (s / mx * 255).astype(np.float32)
    else:
        s = s.astype(np.float32)

    sobel_x = cv2.Sobel(s, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(s, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    # Combine and normalize to [0.5, 1.5]
    combined = local_var / (local_var.max() + 1e-8) + edge_mag / (edge_mag.max() + 1e-8)
    mask_norm = combined / (combined.max() + 1e-8)  # [0, 1]
    mask = 0.5 + mask_norm                           # [0.5, 1.5]
    return mask


def embed_mbpw(image_bgr: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    """
    Embed watermark using MBPW.

    Parameters
    ----------
    image_bgr : BGR image (uint8)
    alpha     : base embedding strength
    lam       : perceptual modulation factor (lambda)
                lam=0 → uniform embedding (ablation, equivalent to DWT)

    Returns
    -------
    Watermarked BGR image (uint8)
    """
    watermark = get_watermark()

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    coeffs = _apply_dwt2(Y)
    cH2, cV2, cD2 = coeffs[1]

    # Build perceptual masks for LH2 (cH2) and HL2 (cV2)
    mask_lh2 = _build_perceptual_mask(cH2)
    mask_hl2 = _build_perceptual_mask(cV2)

    # Effective mask: lambda=0 gives M_eff=1 (no perceptual modulation)
    m_lh2 = 1.0 + lam * (mask_lh2 - 1.0)
    m_hl2 = 1.0 + lam * (mask_hl2 - 1.0)

    flat_lh2 = cH2.flatten()
    flat_hl2 = cV2.flatten()
    flat_mlh2 = m_lh2.flatten()
    flat_mhl2 = m_hl2.flatten()

    combined      = np.concatenate([flat_lh2, flat_hl2])
    combined_mask = np.concatenate([flat_mlh2, flat_mhl2])
    split = len(flat_lh2)

    n_available = len(combined)
    n_embed = min(WATERMARK_LENGTH, n_available)
    indices = get_random_indices(n_available, n_embed)
    wm = watermark[:n_embed]

    for k, idx in enumerate(indices):
        combined[idx] += alpha * combined_mask[idx] * wm[k]

    lh2_new = combined[:split].reshape(cH2.shape)
    hl2_new = combined[split:].reshape(cV2.shape)
    coeffs[1] = (lh2_new, hl2_new, cD2)

    Y_wm = _apply_idwt2(coeffs)
    Y_wm = Y_wm[:Y.shape[0], :Y.shape[1]]

    ycrcb_wm = ycrcb.copy()
    ycrcb_wm[:, :, 0] = np.clip(Y_wm, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb_wm, cv2.COLOR_YCrCb2BGR)


def extract_mbpw(
    original_bgr: np.ndarray,
    attacked_bgr: np.ndarray,
    alpha: float,
    lam: float,
) -> np.ndarray:
    """
    Semi-blind extraction for MBPW.

    Uses mask-weighted correlation of the difference coefficients.
    Returns estimated watermark as {-1, +1} array.
    """
    def _subbands_and_masks(img):
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        Y = ycrcb[:, :, 0].astype(np.float64)
        coeffs = _apply_dwt2(Y)
        cH2, cV2, _ = coeffs[1]
        m_lh2 = 1.0 + lam * (_build_perceptual_mask(cH2) - 1.0)
        m_hl2 = 1.0 + lam * (_build_perceptual_mask(cV2) - 1.0)
        flat_lh2  = cH2.flatten()
        flat_hl2  = cV2.flatten()
        flat_mlh2 = m_lh2.flatten()
        flat_mhl2 = m_hl2.flatten()
        combined      = np.concatenate([flat_lh2, flat_hl2])
        combined_mask = np.concatenate([flat_mlh2, flat_mhl2])
        return combined, combined_mask

    orig_combined, orig_mask = _subbands_and_masks(original_bgr)
    att_combined,  _         = _subbands_and_masks(attacked_bgr)

    n_available = len(orig_combined)
    n_embed = min(WATERMARK_LENGTH, n_available)
    indices = get_random_indices(n_available, n_embed)

    extracted = np.zeros(n_embed)
    for k, idx in enumerate(indices):
        delta = att_combined[idx] - orig_combined[idx]
        m = orig_mask[idx]
        # Normalize by mask to undo perceptual weighting
        val = delta / (m + 1e-8)
        extracted[k] = np.sign(val) if val != 0 else 1.0

    return extracted
