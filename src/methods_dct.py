"""
methods_dct.py
--------------
Baseline 1: DCT Spread-Spectrum Watermarking.

Embedding  : Y channel → 8×8 blocks → DCT → mid-frequency coefficients
             C' = C + alpha * bit
Extraction : SEMI-BLIND / ORIGINAL-ASSISTED
             delta = C_attacked - C_original
             estimated_bit = sign(mean(delta over all embedding positions))
"""

import numpy as np
import cv2
from scipy.fft import dctn, idctn

from watermark_utils import get_watermark, get_random_indices, WATERMARK_LENGTH

# Mid-frequency zig-zag positions in an 8×8 block (rows 3-5, cols 3-5 area)
MID_FREQ_POSITIONS = [
    (2, 5), (3, 4), (3, 5), (4, 3), (4, 4),
    (5, 2), (5, 3), (2, 4), (4, 2), (3, 3),
]


def _get_dct_blocks(Y: np.ndarray):
    """Divide Y channel into 8×8 blocks and apply DCT to each."""
    h, w = Y.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    Y_crop = Y[:h8, :w8].astype(np.float64)
    blocks = Y_crop.reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
    dct_blocks = np.zeros_like(blocks)
    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            dct_blocks[i, j] = dctn(blocks[i, j], norm='ortho')
    return dct_blocks, h8, w8


def _idct_blocks(dct_blocks: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Inverse DCT and reassemble blocks into image."""
    h8, w8 = dct_blocks.shape[0] * 8, dct_blocks.shape[1] * 8
    Y_rec = np.zeros((h8, w8), dtype=np.float64)
    for i in range(dct_blocks.shape[0]):
        for j in range(dct_blocks.shape[1]):
            Y_rec[i*8:(i+1)*8, j*8:(j+1)*8] = idctn(dct_blocks[i, j], norm='ortho')
    return Y_rec


def embed_dct(image_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """
    Embed watermark into the Y channel using DCT spread-spectrum.

    Parameters
    ----------
    image_bgr : BGR image (uint8)
    alpha     : embedding strength

    Returns
    -------
    Watermarked BGR image (uint8)
    """
    watermark = get_watermark()

    # Convert to YCrCb and extract Y
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    dct_blocks, h8, w8 = _get_dct_blocks(Y)
    n_blocks = dct_blocks.shape[0] * dct_blocks.shape[1]
    n_positions = n_blocks * len(MID_FREQ_POSITIONS)

    # Map watermark bits to embedding positions
    n_bits = min(WATERMARK_LENGTH, n_positions)
    indices = get_random_indices(n_positions, n_bits)

    wm = watermark[:n_bits]

    for k, idx in enumerate(indices):
        block_idx = idx // len(MID_FREQ_POSITIONS)
        pos_idx   = idx  % len(MID_FREQ_POSITIONS)
        bi = block_idx // dct_blocks.shape[1]
        bj = block_idx  % dct_blocks.shape[1]
        r, c = MID_FREQ_POSITIONS[pos_idx]
        dct_blocks[bi, bj, r, c] += alpha * wm[k]

    # Reconstruct Y
    Y_wm = _idct_blocks(dct_blocks, h8, w8)

    # Paste back (crop region only)
    Y_out = Y.copy()
    Y_out[:h8, :w8] = Y_wm

    ycrcb_wm = ycrcb.copy()
    ycrcb_wm[:, :, 0] = np.clip(Y_out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb_wm, cv2.COLOR_YCrCb2BGR)


def extract_dct(original_bgr: np.ndarray, attacked_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """
    Semi-blind extraction: recover watermark bits from difference of
    DCT coefficients between attacked and original images.

    Returns estimated watermark as {-1, +1} array.
    """
    def _dct_coefs(img):
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        Y = ycrcb[:, :, 0].astype(np.float64)
        blocks, h8, w8 = _get_dct_blocks(Y)
        return blocks

    orig_blocks = _dct_coefs(original_bgr)
    att_blocks  = _dct_coefs(attacked_bgr)

    n_blocks = orig_blocks.shape[0] * orig_blocks.shape[1]
    n_positions = n_blocks * len(MID_FREQ_POSITIONS)
    n_bits = min(WATERMARK_LENGTH, n_positions)
    indices = get_random_indices(n_positions, n_bits)

    extracted = np.zeros(n_bits)
    for k, idx in enumerate(indices):
        block_idx = idx // len(MID_FREQ_POSITIONS)
        pos_idx   = idx  % len(MID_FREQ_POSITIONS)
        bi = block_idx // orig_blocks.shape[1]
        bj = block_idx  % orig_blocks.shape[1]
        r, c = MID_FREQ_POSITIONS[pos_idx]
        delta = att_blocks[bi, bj, r, c] - orig_blocks[bi, bj, r, c]
        extracted[k] = np.sign(delta) if delta != 0 else 1.0

    return extracted
