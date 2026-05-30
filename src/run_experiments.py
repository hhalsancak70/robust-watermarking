"""
run_experiments.py
------------------
Main experiment runner.

Usage:
    python src/run_experiments.py

Controls
--------
MAX_IMAGES : int or None
    Set to an integer (e.g. 5) to limit how many Kodak images are used.
    None = use all 24 images.

Output
------
results/tables/ — CSV files
results/figures/ — PNG plots
results/images/  — visual grids (first 3 images)
"""

import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Allow running as: python src/run_experiments.py
sys.path.insert(0, str(Path(__file__).parent))

from watermark_utils import get_watermark, get_project_root, get_kodak_images, ensure_dirs
from methods_dct  import embed_dct,  extract_dct
from methods_dwt  import embed_dwt,  extract_dwt
from methods_mbpw import embed_mbpw, extract_mbpw
from attacks      import build_attack_list
from metrics      import compute_psnr, compute_ssim, compute_ber, compute_detection
from visualization import (
    save_image_grid,
    plot_psnr_comparison,
    plot_ssim_comparison,
    plot_jpeg_ber_curve,
    plot_jpeg_detection_curve,
    plot_attack_ber_comparison,
    plot_alpha_tradeoff,
    plot_mbpw_ablation_lambda,
)

warnings.filterwarnings('ignore')

# ============================================================
# USER CONFIGURATION
# ============================================================
MAX_IMAGES   = None        # Set to e.g. 5 to speed up testing
ALPHA_VALUES = [2, 4, 6, 8]
LAMBDA_VALUES = [0.0, 0.5, 1.0, 1.5]  # 0.0 is the ablation case
N_GRID_IMAGES = 3          # save visual grids for first N images
# ============================================================


ROOT = get_project_root()
RESULTS_IMAGES  = ROOT / 'results' / 'images'
RESULTS_FIGURES = ROOT / 'results' / 'figures'
RESULTS_TABLES  = ROOT / 'results' / 'tables'


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


# ============================================================
# Experiment loops
# ============================================================

def run_imperceptibility(images: list, attack_list: list) -> pd.DataFrame:
    """
    For each method × alpha (× lambda for MBPW), measure PSNR and SSIM
    on the watermarked image before any attack.
    """
    rows = []
    watermark = get_watermark()

    configs = []
    for alpha in ALPHA_VALUES:
        configs.append(('DCT',  alpha, None))
        configs.append(('DWT',  alpha, None))
        for lam in LAMBDA_VALUES:
            configs.append(('MBPW', alpha, lam))

    for img_path in tqdm(images, desc='Imperceptibility', unit='img'):
        orig = load_image(img_path)
        img_name = img_path.name

        for method, alpha, lam in configs:
            if method == 'DCT':
                wm_img = embed_dct(orig, alpha)
            elif method == 'DWT':
                wm_img = embed_dwt(orig, alpha)
            else:
                wm_img = embed_mbpw(orig, alpha, lam)

            psnr = compute_psnr(orig, wm_img)
            ssim = compute_ssim(orig, wm_img)

            rows.append({
                'method': method,
                'alpha':  alpha,
                'lambda': lam if lam is not None else float('nan'),
                'image_name': img_name,
                'psnr': round(psnr, 4),
                'ssim': round(ssim, 6),
            })

    return pd.DataFrame(rows)


def run_attacks(images: list, attack_list: list) -> pd.DataFrame:
    """
    For each method × alpha (× lambda) × attack, compute BER and detection.
    """
    rows = []
    watermark = get_watermark()

    configs = []
    for alpha in ALPHA_VALUES:
        configs.append(('DCT',  alpha, None))
        configs.append(('DWT',  alpha, None))
        for lam in LAMBDA_VALUES:
            configs.append(('MBPW', alpha, lam))

    n_configs = len(configs)
    n_attacks  = len(attack_list)

    pbar = tqdm(total=len(images) * n_configs * n_attacks,
                desc='Attack experiments', unit='test')

    for img_path in images:
        orig = load_image(img_path)
        img_name = img_path.name

        for method, alpha, lam in configs:
            # Embed once per configuration
            if method == 'DCT':
                wm_img = embed_dct(orig, alpha)
            elif method == 'DWT':
                wm_img = embed_dwt(orig, alpha)
            else:
                wm_img = embed_mbpw(orig, alpha, lam)

            for att_type, att_level, att_fn in attack_list:
                attacked = att_fn(wm_img)

                # Extract watermark (semi-blind: original image is available)
                if method == 'DCT':
                    extracted = extract_dct(orig, attacked, alpha)
                elif method == 'DWT':
                    extracted = extract_dwt(orig, attacked, alpha)
                else:
                    extracted = extract_mbpw(orig, attacked, alpha, lam)

                ber = compute_ber(watermark, extracted)
                det = compute_detection(ber)

                rows.append({
                    'method':      method,
                    'alpha':       alpha,
                    'lambda':      lam if lam is not None else float('nan'),
                    'image_name':  img_name,
                    'attack_type': att_type,
                    'attack_level': att_level,
                    'ber':         round(ber, 6),
                    'detection':   det,
                })
                pbar.update(1)

    pbar.close()
    return pd.DataFrame(rows)


def save_visual_grids(images: list, n: int):
    """Save image grids for the first n images using JPEG QF=50 as the attack example."""
    print(f"\nSaving visual grids for {n} image(s)...")
    watermark = get_watermark()

    for img_path in images[:n]:
        orig = load_image(img_path)
        img_name = img_path.stem

        for method, alpha, lam in [('DCT', 6, None), ('DWT', 6, None), ('MBPW', 6, 1.0)]:
            if method == 'DCT':
                wm_img = embed_dct(orig, alpha)
            elif method == 'DWT':
                wm_img = embed_dwt(orig, alpha)
            else:
                wm_img = embed_mbpw(orig, alpha, lam)

            # JPEG QF=50 attack
            import cv2 as _cv2
            encode_param = [int(_cv2.IMWRITE_JPEG_QUALITY), 50]
            _, enc = _cv2.imencode('.jpg', wm_img, encode_param)
            attacked = _cv2.imdecode(enc, _cv2.IMREAD_COLOR)

            label = f'{method}_a{alpha}' + (f'_l{lam}' if lam is not None else '')
            out = RESULTS_IMAGES / f'{img_name}_{label}_grid.png'
            save_image_grid(orig, wm_img, attacked, img_name, 'JPEG QF=50', out)

    print(f"  Saved to {RESULTS_IMAGES}/")


def build_summaries(imp_df: pd.DataFrame, att_df: pd.DataFrame):
    """Aggregate to summary tables."""
    # Summary imperceptibility
    sum_imp = (
        imp_df
        .groupby(['method', 'alpha', 'lambda'], dropna=False)
        .agg(average_psnr=('psnr', 'mean'), average_ssim=('ssim', 'mean'))
        .reset_index()
    )

    # Summary attacks
    sum_att = (
        att_df
        .groupby(['method', 'alpha', 'lambda', 'attack_type', 'attack_level'], dropna=False)
        .agg(average_ber=('ber', 'mean'), detection_rate=('detection', 'mean'))
        .reset_index()
    )

    return sum_imp, sum_att


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Robust Watermarking Experiment Runner")
    print("=" * 60)

    ensure_dirs(RESULTS_IMAGES, RESULTS_FIGURES, RESULTS_TABLES)

    images     = get_kodak_images(ROOT, max_images=MAX_IMAGES)
    attack_list = build_attack_list()

    print(f"  Images   : {len(images)}")
    print(f"  Attacks  : {len(attack_list)}")
    print(f"  Alphas   : {ALPHA_VALUES}")
    print(f"  Lambdas  : {LAMBDA_VALUES}")
    print()

    # --- Imperceptibility ---
    imp_df = run_imperceptibility(images, attack_list)
    imp_df.to_csv(RESULTS_TABLES / 'imperceptibility_results.csv', index=False)
    print(f"  Saved: imperceptibility_results.csv ({len(imp_df)} rows)")

    # --- Attack experiments ---
    att_df = run_attacks(images, attack_list)
    att_df.to_csv(RESULTS_TABLES / 'attack_results.csv', index=False)
    print(f"  Saved: attack_results.csv ({len(att_df)} rows)")

    # --- Summaries ---
    sum_imp, sum_att = build_summaries(imp_df, att_df)
    sum_imp.to_csv(RESULTS_TABLES / 'summary_imperceptibility.csv', index=False)
    sum_att.to_csv(RESULTS_TABLES / 'summary_attacks.csv', index=False)
    print(f"  Saved: summary_imperceptibility.csv, summary_attacks.csv")

    # --- Visual grids ---
    save_visual_grids(images, N_GRID_IMAGES)

    # --- Figures ---
    print("\nGenerating figures...")

    plot_psnr_comparison(sum_imp, RESULTS_FIGURES / 'psnr_comparison.png')
    plot_ssim_comparison(sum_imp, RESULTS_FIGURES / 'ssim_comparison.png')
    plot_jpeg_ber_curve(sum_att, RESULTS_FIGURES / 'jpeg_ber_curve.png')
    plot_jpeg_detection_curve(sum_att, RESULTS_FIGURES / 'jpeg_detection_curve.png')
    plot_attack_ber_comparison(sum_att, RESULTS_FIGURES / 'attack_ber_comparison.png')
    plot_alpha_tradeoff(imp_df, sum_att, RESULTS_FIGURES / 'alpha_tradeoff.png')
    plot_mbpw_ablation_lambda(sum_att, RESULTS_FIGURES / 'mbpw_ablation_lambda.png')

    print(f"  Saved 7 figures to {RESULTS_FIGURES}/")

    print("\n" + "=" * 60)
    print("  All done!")
    print(f"  Tables  → {RESULTS_TABLES}/")
    print(f"  Figures → {RESULTS_FIGURES}/")
    print(f"  Images  → {RESULTS_IMAGES}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
