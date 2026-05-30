"""
attacks.py
----------
Common image attacks for watermark robustness testing.

Each attack function takes a BGR uint8 image and returns a BGR uint8 image.
"""

import numpy as np
import cv2
from PIL import Image
import io


def no_attack(image_bgr: np.ndarray) -> np.ndarray:
    """Identity — no modification."""
    return image_bgr.copy()


def jpeg_attack(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """
    JPEG recompression attack.

    Encode to JPEG in memory at the given quality factor and decode back.
    Quality in {10, 30, 50, 70, 90}.
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode('.jpg', image_bgr, encode_param)
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def awgn_attack(image_bgr: np.ndarray, sigma: float) -> np.ndarray:
    """
    Additive White Gaussian Noise.

    sigma in {1, 3, 5, 10}.
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(0, sigma, image_bgr.shape)
    noisy = image_bgr.astype(np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_blur_attack(image_bgr: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    Gaussian blur attack.

    kernel_size in {3, 5}.
    """
    return cv2.GaussianBlur(image_bgr, (kernel_size, kernel_size), 0)


def resize_attack(image_bgr: np.ndarray, scale: float) -> np.ndarray:
    """
    Downsample then upsample back to original size.

    scale in {0.75, 0.50}.
    """
    h, w = image_bgr.shape[:2]
    small_h = max(1, int(h * scale))
    small_w = max(1, int(w * scale))
    small = cv2.resize(image_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored


# ---------------------------------------------------------------------------
# Attack registry
# Each entry: (attack_type, attack_level, function, kwargs)
# ---------------------------------------------------------------------------

def build_attack_list() -> list:
    """Return list of (attack_type, attack_level, callable) tuples."""
    attacks = []

    # No attack
    attacks.append(('none', 'none', lambda img: no_attack(img)))

    # JPEG
    for q in [90, 70, 50, 30, 10]:
        attacks.append(('jpeg', str(q), lambda img, _q=q: jpeg_attack(img, _q)))

    # AWGN
    for s in [1, 3, 5, 10]:
        attacks.append(('awgn', str(s), lambda img, _s=s: awgn_attack(img, _s)))

    # Gaussian blur
    for k in [3, 5]:
        attacks.append(('blur', str(k), lambda img, _k=k: gaussian_blur_attack(img, _k)))

    # Resize
    for sc in [0.75, 0.50]:
        label = f'{sc:.2f}'
        attacks.append(('resize', label, lambda img, _sc=sc: resize_attack(img, _sc)))

    return attacks
