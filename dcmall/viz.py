"""Figures for the DC Mall pipeline."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

TEXT, TEXT_2, GRID, EDGE = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
# Seven fixed class colours (validated categorical order); the legend and the
# per-class tables carry identity as well, so colour is never the only cue.
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
DISAGREE = "#dc3c3d"
AGREE = "#d9d9d9"


def stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.empty_like(rgb, dtype=np.float64)
    for i in range(rgb.shape[-1]):
        lo, hi = np.percentile(rgb[..., i], (2, 98))
        out[..., i] = np.clip((rgb[..., i] - lo) / (hi - lo + 1e-12), 0, 1)
    return out


def class_rgb(labels: np.ndarray, n: int) -> np.ndarray:
    return ListedColormap(CLASS_COLORS[:n])(labels.astype(int))[..., :3]


def _frame(ax, title):
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(EDGE)


def class_legend(fig, n, names=None, extra=()):
    names = names or [f"Class {i + 1}" for i in range(n)]
    handles = [Patch(facecolor=CLASS_COLORS[i], label=names[i]) for i in range(n)] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 9), frameon=False,
               fontsize=9, labelcolor=TEXT, handlelength=1.2)


def plot_step1(false_rgb_small, dm_rgb_full, emb, emb_labels, n, path):
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 3.2])
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(false_rgb_small, interpolation="nearest")
    _frame(ax1, "Down-sampled\nimage (60/27/17)")
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(dm_rgb_full, interpolation="nearest")
    _frame(ax2, "Diffusion comps\n1/2/3 as RGB")
    ax3 = fig.add_subplot(gs[2], projection="3d")
    for c in range(n):
        m = emb_labels == c
        ax3.scatter(emb[m, 0], emb[m, 1], emb[m, 2], s=8, color=CLASS_COLORS[c],
                    edgecolors="white", linewidths=0.3, depthshade=False)
    ax3.set_xlabel("Component 1", color=TEXT_2, fontsize=9)
    ax3.set_ylabel("Component 2", color=TEXT_2, fontsize=9)
    ax3.set_zlabel("Component 3", color=TEXT_2, fontsize=9)
    ax3.tick_params(labelsize=7, colors=TEXT_2)
    ax3.set_box_aspect(None, zoom=0.85)
    ax3.set_title("Diffusion-map coordinates of the\ndown-sampled pixels (colour = k-means class)",
                  color=TEXT, fontsize=10, loc="left")
    class_legend(fig, n)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_maps(false_rgb, kmeans_map, pso_map, n, path, acc=None):
    disagree = kmeans_map != pso_map
    diff = np.where(disagree[..., None], matplotlib.colors.to_rgb(DISAGREE), matplotlib.colors.to_rgb(AGREE))
    title3 = "PSO + 1-NN classification"
    if acc is not None:
        title3 += f"\n(test accuracy {acc * 100:.2f}%)"
    fig, axes = plt.subplots(1, 4, figsize=(13, 10))
    for ax, img, t in zip(axes, [false_rgb, class_rgb(kmeans_map, n), class_rgb(pso_map, n), diff],
                          ["False colour\n(bands 60/27/17)", "k-means, k = 7\n(taken as true classes)",
                           title3, f"Disagreements\n({int(disagree.sum()):,} of {disagree.size:,} pixels)"]):
        ax.imshow(img, interpolation="nearest")
        _frame(ax, t)
    class_legend(fig, n, extra=(Patch(facecolor=DISAGREE, label="Disagree"),))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, title, path):
    cm = np.asarray(cm)
    n = len(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.nan_to_num(cm / cm.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                    color="white" if frac[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(n), [str(i + 1) for i in range(n)])
    ax.set_yticks(range(n), [str(i + 1) for i in range(n)])
    ax.set_xlabel("Predicted class", color=TEXT_2)
    ax.set_ylabel("True class (k-means)", color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pso_convergence(history, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(np.arange(len(history)), history, color=CLASS_COLORS[0], lw=2)
    ax.set_xlabel("Iteration", color=TEXT_2)
    ax.set_ylabel("Mean squared distance\nto nearest centre", color=TEXT_2)
    ax.set_title("PSO clustering: global-best cost", color=TEXT, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(EDGE)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
