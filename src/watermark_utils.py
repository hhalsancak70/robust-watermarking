"""
watermark_utils.py
------------------
Shared utilities: watermark generation, seed management, path helpers.

NOTE (Semi-Blind Extraction):
    All three methods use original-assisted (semi-blind) extraction.
    During extraction, the original unwatermarked image is available
    alongside the (possibly attacked) watermarked image. The embedded
    bits are estimated from the difference between attacked and original
    coefficients. This is intentional for coursework benchmarking
    to ensure stable and reproducible BER measurements.
"""

import numpy as np
from pathlib import Path

SEED = 42
WATERMARK_LENGTH = 1000  # number of bits


def get_watermark(length: int = WATERMARK_LENGTH, seed: int = SEED) -> np.ndarray:
    """Generate a fixed binary watermark as {-1, +1} array."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=length)  # 0 or 1
    return 2 * bits - 1  # map to {-1, +1}


def get_random_indices(n_available: int, n_bits: int, seed: int = SEED) -> np.ndarray:
    """Select n_bits random indices from n_available positions."""
    rng = np.random.default_rng(seed + 1)
    indices = rng.choice(n_available, size=n_bits, replace=False)
    return np.sort(indices)


def ensure_dirs(*paths):
    """Create directories if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_project_root() -> Path:
    """Return the project root (parent of src/)."""
    return Path(__file__).parent.parent


def get_kodak_images(root: Path, max_images: int = None) -> list:
    """
    Return sorted list of .png image paths in data/kodak/.
    Raises FileNotFoundError with a clear message if folder is missing.
    """
    kodak_dir = root / "data" / "kodak"
    if not kodak_dir.exists():
        raise FileNotFoundError(
            f"Kodak dataset folder not found: {kodak_dir}\n"
            "Please place kodim01.png ... kodim24.png inside data/kodak/."
        )
    images = sorted(kodak_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG images found in {kodak_dir}")
    if max_images is not None:
        images = images[:max_images]
    return images
