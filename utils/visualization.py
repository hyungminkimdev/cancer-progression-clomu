"""Plotting helpers for the fitness model — beta heatmap, alpha bars,
ground-truth recovery comparison, and top-k predicted trajectories."""
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def _to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def plot_beta_heatmap(beta, gene_names, title="Learned beta", ax=None, vmax=None):
    beta = _to_np(beta)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    if vmax is None:
        vmax = float(np.max(np.abs(beta))) or 1.0
    sns.heatmap(
        beta,
        xticklabels=gene_names,
        yticklabels=gene_names,
        cmap="RdBu_r",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        ax=ax,
        square=True,
        cbar_kws={"label": "beta_ij"},
    )
    ax.set_xlabel("target mutation j")
    ax.set_ylabel("present mutation i")
    ax.set_title(title)
    return ax


def plot_alpha_bars(alpha, gene_names, title="Learned alpha", ax=None):
    alpha = _to_np(alpha)
    order = np.argsort(alpha)[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(alpha)), alpha[order], color="steelblue")
    ax.set_xticks(range(len(alpha)))
    ax.set_xticklabels([gene_names[i] for i in order], rotation=60, ha="right")
    ax.set_ylabel("alpha_j (independent fitness)")
    ax.set_title(title)
    return ax


def plot_beta_recovery(beta_true, beta_learned, gene_names):
    beta_true = _to_np(beta_true)
    beta_learned = _to_np(beta_learned)
    vmax = float(max(np.abs(beta_true).max(), np.abs(beta_learned).max())) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    plot_beta_heatmap(beta_true, gene_names, title="Ground truth beta", ax=axes[0], vmax=vmax)
    plot_beta_heatmap(beta_learned, gene_names, title="Learned beta", ax=axes[1], vmax=vmax)
    plt.tight_layout()
    return fig


def plot_training_curve(history):
    """history: list of (total_loss, nll, l1) tuples per epoch."""
    history = np.asarray(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history[:, 1], label="NLL")
    ax.plot(history[:, 2], label="|beta|_1", alpha=0.6)
    ax.plot(history[:, 0], label="total", linestyle=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.set_title("Training")
    return fig


def plot_beta_comparison(
    beta_a, gene_names_a, label_a,
    beta_b, gene_names_b, label_b,
    title: str = "beta heatmap comparison",
):
    """Side-by-side beta heatmaps over the *intersection* of the two gene
    panels (so the same gene is at the same row/col on both sides).
    """
    beta_a = _to_np(beta_a)
    beta_b = _to_np(beta_b)
    common = sorted(set(gene_names_a) & set(gene_names_b))
    ia = [gene_names_a.index(g) for g in common]
    ib = [gene_names_b.index(g) for g in common]
    sub_a = beta_a[np.ix_(ia, ia)]
    sub_b = beta_b[np.ix_(ib, ib)]
    vmax = float(max(np.abs(sub_a).max(), np.abs(sub_b).max())) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    plot_beta_heatmap(sub_a, common, title=label_a, ax=axes[0], vmax=vmax)
    plot_beta_heatmap(sub_b, common, title=label_b, ax=axes[1], vmax=vmax)
    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_top_trajectories(model, gene_names: List[str], k: int = 5, max_steps: int = 4, device="cpu"):
    """Beam-search the top-k highest-probability trajectories from the empty genotype."""
    model.eval()
    m = len(gene_names)
    beams = [(0.0, np.zeros(m, dtype=np.int8), [])]

    for _ in range(max_steps):
        candidates = []
        for lp, V, traj in beams:
            if V.sum() >= m:
                candidates.append((lp, V, traj))
                continue
            with torch.no_grad():
                Vt = torch.tensor(V, dtype=torch.float32, device=device).unsqueeze(0)
                logp = model.log_prob_next(Vt).squeeze(0).cpu().numpy()
            top = np.argsort(logp)[::-1][:k]
            for j in top:
                if not np.isfinite(logp[j]) or V[j] == 1:
                    continue
                V_new = V.copy()
                V_new[j] = 1
                candidates.append((lp + float(logp[j]), V_new, traj + [gene_names[j]]))
        candidates.sort(key=lambda x: -x[0])
        beams = candidates[:k]

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(beams) + 1))
    ys = np.arange(len(beams))
    probs = np.exp([b[0] for b in beams])
    ax.barh(ys, probs, color="seagreen")
    for y, (lp, _, traj) in zip(ys, beams):
        ax.text(np.exp(lp), y, "  " + " -> ".join(traj), va="center", fontsize=10)
    ax.set_yticks([])
    ax.set_xlabel("trajectory probability")
    ax.set_title(f"Top {len(beams)} predicted mutation trajectories")
    plt.tight_layout()
    return fig
