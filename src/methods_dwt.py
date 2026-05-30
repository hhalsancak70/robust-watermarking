"""
methods_dwt.py
--------------
Baseline 2: Simple DWT Watermarking.

Embedding  : Y channel → 2-level Haar DWT → embed bits into LH2 + HL2
             C' = C + alpha * bit
Extraction : SEMI-BLIND / ORIGINAL-ASSISTED
             delta = C_attacked - C_original
             estimated_bit = sign(mean(delta over embedding positions))
"""

import numpy as np
import cv2
import pywt

from watermark_utils import get_watermark, get_random_indices, WATERMARK_LENGTH


def _apply_dwt2(Y: np.ndarray, wavelet: str = 'haar', level: int = 2):
    """Apply multi-level 2D DWT. Returns coefficients list."""
    return pywt.wavedec2(Y.astype(np.float64), wavelet=wavelet, level=level)


def _apply_idwt2(coeffs, wavelet: str = 'haar') -> np.ndarray:
    """Inverse 2D DWT."""
    return pywt.waverec2(coeffs, wavelet=wavelet)


def _get_embed_positions(lh2: np.ndarray, hl2: np.ndarray, n_bits: int):
    """
    Flatten LH2 and HL2 into a combined array and pick embedding positions.
    Returns flat arrays and the split index.
    """
    flat_lh2 = lh2.flatten()
    flat_hl2 = hl2.flatten()
    combined = np.concatenate([flat_lh2, flat_hl2])
    split = len(flat_lh2)
    n_available = len(combined)
    n_embed = min(n_bits, n_available)
    indices = get_random_indices(n_available, n_embed)
    return combined, split, indices, n_embed


def embed_dwt(image_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """
    Embed watermark into LH2 and HL2 subbands via 2-level Haar DWT.

    Parameters
    ----------
    image_bgr : BGR image (uint8)
    alpha     : embedding strength

    Returns
    -------
    Watermarked BGR image (uint8)
    """
    watermark = get_watermark()

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    coeffs = _apply_dwt2(Y)
    # coeffs[0] = cA2, coeffs[1] = (cH2, cV2, cD2), coeffs[2] = (cH1, cV1, cD1)
    cH2, cV2, cD2 = coeffs[1]

    lh2 = cH2.copy()
    hl2 = cV2.copy()

    combined, split, indices, n_embed = _get_embed_positions(lh2, hl2, WATERMARK_LENGTH)
    wm = watermark[:n_embed]

    for k, idx in enumerate(indices):
        combined[idx] += alpha * wm[k]

    # Write back
    lh2_new = combined[:split].reshape(lh2.shape)
    hl2_new = combined[split:].reshape(hl2.shape)
    coeffs[1] = (lh2_new, hl2_new, cD2)

    Y_wm = _apply_idwt2(coeffs)
    # DWT reconstruction may add/remove 1 pixel due to odd sizes
    Y_wm = Y_wm[:Y.shape[0], :Y.shape[1]]

    ycrcb_wm = ycrcb.copy()
    ycrcb_wm[:, :, 0] = np.clip(Y_wm, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb_wm, cv2.COLOR_YCrCb2BGR)


def extract_dwt(original_bgr: np.ndarray, attacked_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """
    Semi-blind extraction from DWT subbands.

    Returns estimated watermark as {-1, +1} array.
    """
    def _subbands(img):
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        Y = ycrcb[:, :, 0].astype(np.float64)
        coeffs = _apply_dwt2(Y)
        cH2, cV2, _ = coeffs[1]
        return cH2.flatten(), cV2.flatten()

    orig_lh2, orig_hl2 = _subbands(original_bgr)
    att_lh2,  att_hl2  = _subbands(attacked_bgr)

    orig_combined = np.concatenate([orig_lh2, orig_hl2])
    att_combined  = np.concatenate([att_lh2,  att_hl2])

    n_available = len(orig_combined)
    split = len(orig_lh2)  # not used for extraction directly
    n_embed = min(WATERMARK_LENGTH, n_available)
    indices = get_random_indices(n_available, n_embed)

    extracted = np.zeros(n_embed)
    for k, idx in enumerate(indices):
        delta = att_combined[idx] - orig_combined[idx]
        extracted[k] = np.sign(delta) if delta != 0 else 1.0

    return extracted
