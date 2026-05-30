"""
visualization.py
----------------
All plotting and image-grid saving functions.
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Image grids
# ---------------------------------------------------------------------------

def save_image_grid(
    original_bgr: np.ndarray,
    watermarked_bgr: np.ndarray,
    attacked_bgr: np.ndarray,
    image_name: str,
    attack_label: str,
    out_path: Path,
):
    """
    Save a 4-panel grid:
      [Original | Watermarked | Attacked (e.g. JPEG QF=50) | Diff Map]
    """
    diff = np.abs(watermarked_bgr.astype(np.float32) - original_bgr.astype(np.float32))
    diff_disp = (diff / diff.max() * 255).astype(np.uint8) if diff.max() > 0 else diff.astype(np.uint8)

    panels = [
        (cv2.cvtColor(original_bgr,    cv2.COLOR_BGR2RGB), 'Original'),
        (cv2.cvtColor(watermarked_bgr, cv2.COLOR_BGR2RGB), 'Watermarked'),
        (cv2.cvtColor(attacked_bgr,    cv2.COLOR_BGR2RGB), f'Attacked ({attack_label})'),
        (cv2.cvtColor(diff_disp,       cv2.COLOR_BGR2RGB), 'Diff Map (orig vs wm)'),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(image_name, fontsize=13, fontweight='bold')
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Imperceptibility bar plots
# ---------------------------------------------------------------------------

def plot_psnr_comparison(summary_df: pd.DataFrame, out_path: Path):
    """Bar plot: average PSNR per method (best alpha per method)."""
    # Pick best alpha per method (highest PSNR = lowest distortion)
    best = summary_df.loc[summary_df.groupby('method')['average_psnr'].idxmax()]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    bars = ax.bar(best['method'], best['average_psnr'], color=colors[:len(best)], edgecolor='black')
    ax.bar_label(bars, fmt='%.1f dB', padding=3)
    ax.set_ylabel('Average PSNR (dB)', fontsize=12)
    ax.set_title('Imperceptibility: Average PSNR by Method', fontsize=13)
    ax.set_ylim(0, best['average_psnr'].max() * 1.15)
    ax.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ssim_comparison(summary_df: pd.DataFrame, out_path: Path):
    """Bar plot: average SSIM per method."""
    best = summary_df.loc[summary_df.groupby('method')['average_ssim'].idxmax()]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    bars = ax.bar(best['method'], best['average_ssim'], color=colors[:len(best)], edgecolor='black')
    ax.bar_label(bars, fmt='%.4f', padding=3)
    ax.set_ylabel('Average SSIM', fontsize=12)
    ax.set_title('Imperceptibility: Average SSIM by Method', fontsize=13)
    ax.set_ylim(0.9, 1.01)
    ax.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Attack curves
# ---------------------------------------------------------------------------

def plot_jpeg_ber_curve(attack_df: pd.DataFrame, out_path: Path):
    """Line plot: BER vs JPEG quality for all methods (best alpha per method)."""
    jpeg_df = attack_df[attack_df['attack_type'] == 'jpeg'].copy()
    jpeg_df['attack_level'] = jpeg_df['attack_level'].astype(int)
    jpeg_df = jpeg_df.sort_values('attack_level')

    # Pick the alpha that gives lowest average BER per method
    best_alpha = (
        jpeg_df.groupby(['method', 'alpha'])['average_ber']
        .mean()
        .reset_index()
        .loc[lambda df: df.groupby('method')['average_ber'].transform('min') == df['average_ber']]
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'DCT': '#2196F3', 'DWT': '#4CAF50', 'MBPW': '#FF5722'}
    markers = {'DCT': 'o', 'DWT': 's', 'MBPW': '^'}

    for method in jpeg_df['method'].unique():
        row = best_alpha[best_alpha['method'] == method]
        if row.empty:
            continue
        alpha = row['alpha'].values[0]
        sub = jpeg_df[(jpeg_df['method'] == method) & (jpeg_df['alpha'] == alpha)]
        sub = sub.groupby('attack_level')['average_ber'].mean().reset_index()
        ax.plot(sub['attack_level'], sub['average_ber'],
                label=f'{method} (α={alpha})',
                color=colors.get(method, None),
                marker=markers.get(method, 'o'), linewidth=2)

    ax.axhline(0.15, color='red', linestyle='--', linewidth=1.2, label='Detection threshold (BER=0.15)')
    ax.set_xlabel('JPEG Quality Factor', fontsize=12)
    ax.set_ylabel('Average BER', fontsize=12)
    ax.set_title('BER vs JPEG Quality Factor', fontsize=13)
    ax.legend()
    ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_jpeg_detection_curve(attack_df: pd.DataFrame, out_path: Path):
    """Line plot: Detection Rate vs JPEG quality for all methods."""
    jpeg_df = attack_df[attack_df['attack_type'] == 'jpeg'].copy()
    jpeg_df['attack_level'] = jpeg_df['attack_level'].astype(int)
    jpeg_df = jpeg_df.sort_values('attack_level')

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'DCT': '#2196F3', 'DWT': '#4CAF50', 'MBPW': '#FF5722'}
    markers = {'DCT': 'o', 'DWT': 's', 'MBPW': '^'}

    for method in jpeg_df['method'].unique():
        sub = jpeg_df[jpeg_df['method'] == method]
        # Average detection rate across alpha settings
        sub = sub.groupby('attack_level')['detection_rate'].mean().reset_index()
        ax.plot(sub['attack_level'], sub['detection_rate'],
                label=method,
                color=colors.get(method, None),
                marker=markers.get(method, 'o'), linewidth=2)

    ax.set_xlabel('JPEG Quality Factor', fontsize=12)
    ax.set_ylabel('Detection Rate', fontsize=12)
    ax.set_title('Detection Rate vs JPEG Quality Factor', fontsize=13)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_attack_ber_comparison(attack_df: pd.DataFrame, out_path: Path):
    """Grouped bar: average BER under AWGN, blur, resize per method."""
    target_attacks = ['awgn', 'blur', 'resize']
    sub = attack_df[attack_df['attack_type'].isin(target_attacks)]
    sub = sub.groupby(['method', 'attack_type'])['average_ber'].mean().unstack(fill_value=0)

    # Ensure column order
    sub = sub.reindex(columns=target_attacks, fill_value=0)

    fig, ax = plt.subplots(figsize=(9, 5))
    sub.plot(kind='bar', ax=ax, edgecolor='black')
    ax.set_xlabel('Method', fontsize=12)
    ax.set_ylabel('Average BER', fontsize=12)
    ax.set_title('BER under AWGN, Blur, and Resize Attacks', fontsize=13)
    ax.axhline(0.15, color='red', linestyle='--', linewidth=1.2, label='Detection threshold')
    ax.legend(title='Attack', loc='upper right')
    ax.grid(axis='y', alpha=0.4)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_alpha_tradeoff(imp_df: pd.DataFrame, attack_df: pd.DataFrame, out_path: Path):
    """
    Dual-axis line plot: PSNR and BER (no-attack) vs alpha for each method.
    Shows the tradeoff between imperceptibility and robustness.
    """
    # PSNR vs alpha (average over images)
    psnr_alpha = imp_df.groupby(['method', 'alpha'])['psnr'].mean().reset_index()

    # BER under no-attack vs alpha
    no_att = attack_df[attack_df['attack_type'] == 'none']
    ber_alpha = no_att.groupby(['method', 'alpha'])['average_ber'].mean().reset_index()

    methods = psnr_alpha['method'].unique()
    colors = {'DCT': '#2196F3', 'DWT': '#4CAF50', 'MBPW': '#FF5722'}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Alpha Trade-off: Imperceptibility vs Robustness', fontsize=13)

    for method in methods:
        c = colors.get(method, None)
        p = psnr_alpha[psnr_alpha['method'] == method].sort_values('alpha')
        b = ber_alpha[ber_alpha['method'] == method].sort_values('alpha')
        ax1.plot(p['alpha'], p['psnr'], marker='o', label=method, color=c, linewidth=2)
        ax2.plot(b['alpha'], b['average_ber'], marker='o', label=method, color=c, linewidth=2)

    ax1.set_xlabel('Alpha (embedding strength)', fontsize=11)
    ax1.set_ylabel('Average PSNR (dB)', fontsize=11)
    ax1.set_title('PSNR vs Alpha')
    ax1.legend(); ax1.grid(alpha=0.4)

    ax2.set_xlabel('Alpha (embedding strength)', fontsize=11)
    ax2.set_ylabel('Average BER (no attack)', fontsize=11)
    ax2.set_title('BER vs Alpha')
    ax2.axhline(0.15, color='red', linestyle='--', linewidth=1.2, label='Detection threshold')
    ax2.legend(); ax2.grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mbpw_ablation_lambda(attack_df: pd.DataFrame, out_path: Path):
    """
    Line plot: BER vs attack type for different lambda values in MBPW.
    Lambda=0 is the ablation (degenerates to simple DWT).
    """
    mbpw = attack_df[attack_df['method'] == 'MBPW'].copy()
    if mbpw.empty:
        return

    # Aggregate BER per lambda and attack_type
    agg = mbpw.groupby(['lambda', 'attack_type'])['average_ber'].mean().reset_index()
    lambdas = sorted(agg['lambda'].unique())
    attack_types = agg['attack_type'].unique()

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = plt.cm.viridis(np.linspace(0.1, 0.9, len(lambdas)))

    for lam, color in zip(lambdas, palette):
        sub = agg[agg['lambda'] == lam].sort_values('attack_type')
        label = f'λ={lam}' + (' (ablation)' if lam == 0.0 else '')
        ax.plot(sub['attack_type'], sub['average_ber'], marker='o',
                label=label, color=color, linewidth=2)

    ax.axhline(0.15, color='red', linestyle='--', linewidth=1.2, label='Detection threshold')
    ax.set_xlabel('Attack Type', fontsize=12)
    ax.set_ylabel('Average BER', fontsize=12)
    ax.set_title('MBPW Ablation: Effect of Lambda on BER', fontsize=13)
    ax.legend()
    ax.grid(alpha=0.4)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
