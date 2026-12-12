"""
Hyperspectral Data Analysis Project - Part 3: DAFE vs DBFE vs NWFE

Uses the training statistics (training fields and spectral subclasses) and the test
fields of Part 1. For each feature-extraction method:
  1. transform the data, classify with quadratic maximum likelihood using the first
     1, 2, ..., 15 features, and plot test accuracy; save a thematic image and a
     probability results image for the first 10 features
  2. plot the magnitude of the first 5 eigenfunctions (eigenvectors) against the
     original feature (band) number

Methods
  DAFE  Discriminant Analysis Feature Extraction (Fisher): between-class vs
        within-class scatter of the subclass means. At most (subclasses - 1) features.
  DBFE  Decision Boundary Feature Extraction (Lee & Landgrebe 1993): unit normals to
        the quadratic ML decision boundary, found between nearby correctly classified
        training samples of different information classes; eigenvectors of the
        averaged outer products of the normals. No preprocessing transformation.
  NWFE  Nonparametric Weighted Feature Extraction (Kuo & Landgrebe 2004): scatter
        matrices built from distance-weighted local means, which emphasises samples
        near the class boundaries; within-class scatter regularised 0.5 S + 0.5 diag(S).

The probability results image shows, for every pixel, how typical it is of the class it
was assigned to: the chi-square probability of its Mahalanobis distance to that subclass
(MultiSpec's "probability of correct classification" style output).

Usage:
    python part3_feature_extraction.py --data data/dc.tif --project data/dctest.project
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.linalg import eigh
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf

from part1_dafe_quadratic_ml import (CLASS_COLORS, CLASSES, QuadraticML, accuracy_table, dafe,
                                     prepare, stretch_rgb)

METHODS = ["DAFE", "DBFE", "NWFE"]
METHOD_COLORS = {"DAFE": "#257de0", "DBFE": "#f47230", "NWFE": "#00b894"}
EIG_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]


# ----------------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------------
def subsample(sub, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for s in np.unique(sub):
        i = np.flatnonzero(sub == s)
        idx.append(i if len(i) <= per_class else rng.choice(i, per_class, replace=False))
    return np.sort(np.concatenate(idx))


def dbfe(x, sub, sub_info, per_class=60, seed=0):
    """Decision Boundary Feature Extraction for a quadratic (Gaussian ML) classifier."""
    x = x.astype(np.float64)
    n_sub, d = sub.max() + 1, x.shape[1]
    means, inv, logdet = [], [], []
    for s in range(n_sub):
        cov = LedoitWolf().fit(x[sub == s]).covariance_   # 191-band covariances need shrinkage
        sign, ld = np.linalg.slogdet(cov)
        means.append(x[sub == s].mean(0)); inv.append(np.linalg.inv(cov)); logdet.append(ld)
    means, inv, logdet = np.array(means), np.array(inv), np.array(logdet)

    def g(z, j):  # discriminant of subclass j for rows of z
        dz = z - means[j]
        return -0.5 * logdet[j] - 0.5 * np.einsum("ij,jk,ik->i", dz, inv[j], dz)

    keep = subsample(sub, per_class, seed)
    xs, ss = x[keep], sub[keep]
    G = np.stack([g(xs, j) for j in range(n_sub)], 1)
    correct = sub_info[G.argmax(1)] == sub_info[ss]
    sigma = np.zeros((d, d))
    n_pts = 0
    for i in range(n_sub):
        for j in range(n_sub):
            if sub_info[i] == sub_info[j]:
                continue
            a = xs[(ss == i) & correct]
            b = xs[(ss == j) & correct]
            if len(a) == 0 or len(b) == 0:
                continue
            # nearest correctly classified sample of subclass j for every sample of i
            d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
            bb = b[d2.argmin(1)]
            lo, hi = np.zeros(len(a)), np.ones(len(a))
            for _ in range(25):  # bisection for h(t) = g_i - g_j = 0 along the segment
                t = (lo + hi) / 2
                p = a + t[:, None] * (bb - a)
                h = g(p, i) - g(p, j)
                lo = np.where(h > 0, t, lo)
                hi = np.where(h > 0, hi, t)
            p = a + ((lo + hi) / 2)[:, None] * (bb - a)
            hp = g(p, i) - g(p, j)
            ok = np.abs(hp) < 1e-3 * (np.abs(g(a, i) - g(a, j)) + 1)
            # gradient of h: -inv_i (p - m_i) + inv_j (p - m_j)
            nrm = -(p - means[i]) @ inv[i] + (p - means[j]) @ inv[j]
            nrm = nrm[ok] / np.linalg.norm(nrm[ok], axis=1, keepdims=True)
            sigma += nrm.T @ nrm
            n_pts += len(nrm)
    sigma /= max(n_pts, 1)
    vals, vecs = np.linalg.eigh(sigma)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order], n_pts


def nwfe(x, sub, per_class=200, seed=0):
    """Nonparametric Weighted Feature Extraction (Kuo & Landgrebe 2004)."""
    keep = subsample(sub, per_class, seed)
    x = x[keep].astype(np.float64)
    s_ = sub[keep]
    classes = np.unique(s_)
    L, d = len(classes), x.shape[1]
    sq = (x ** 2).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0))
    sb, sw = np.zeros((d, d)), np.zeros((d, d))
    for i in classes:
        ii = np.flatnonzero(s_ == i)
        xi = x[ii]
        for j in classes:
            jj = np.flatnonzero(s_ == j)
            dij = dist[np.ix_(ii, jj)].copy()
            if i == j:
                np.fill_diagonal(dij, np.inf)            # a sample is not its own neighbour
            w = 1.0 / np.maximum(dij, 1e-12)
            w /= w.sum(1, keepdims=True)
            local_mean = w @ x[jj]                       # M_j(x_k)
            diff = xi - local_mean
            lam = 1.0 / np.maximum(np.linalg.norm(diff, axis=1), 1e-12)
            lam /= lam.sum()
            sc = (diff * lam[:, None]).T @ diff          # sum_k lambda_k diff diff'
            if i == j:
                sw += sc / L
            else:
                sb += sc / L
    sw = 0.5 * sw + 0.5 * np.diag(np.diag(sw))
    vals, vecs = eigh(sb, sw)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


# ----------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------
def style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)


def fig_accuracy(ks, acc, path):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m in METHODS:
        ax.plot(ks, acc[m], color=METHOD_COLORS[m], lw=2, marker="o", ms=5, label=m)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of features (first k transformed features)", color="#666666")
    ax.set_ylabel("Test accuracy (%)", color="#666666")
    ax.set_title("Quadratic ML test accuracy vs number of features", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_eigen(vecs, method, path, n=5):
    fig, ax = plt.subplots(figsize=(9, 4))
    bands = np.arange(1, vecs.shape[0] + 1)
    for e in range(n):
        v = vecs[:, e] / np.linalg.norm(vecs[:, e])
        ax.plot(bands, np.abs(v), color=EIG_COLORS[e], lw=1.6, label=f"Eigenfunction {e + 1}")
    ax.set_xlabel("Original feature (band) number", color="#666666")
    ax.set_ylabel("|coefficient| (unit-length vector)", color="#666666")
    ax.set_title(f"{method}: magnitude of the first {n} eigenfunctions", loc="left", fontsize=11)
    ax.set_xlim(1, vecs.shape[0])
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_maps(rgb, class_map, prob_map, method, k, acc, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 15.5))
    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title("Colour IR (60/27/17)", loc="left", fontsize=10)
    axes[1].imshow(class_map, cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=6.5, interpolation="nearest")
    axes[1].set_title(f"{method}, {k} features: thematic\n(test accuracy {acc:.1f}%)", loc="left", fontsize=10)
    im = axes[2].imshow(100 * prob_map, cmap="Blues_r", vmin=0, vmax=100, interpolation="nearest")
    axes[2].set_title(f"{method}, {k} features: probability\nof assigned class (%)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes[2], fraction=0.05, pad=0.02, shrink=0.4)
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in zip(CLASSES, CLASS_COLORS)],
               loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def top_bands(v, n=5):
    v = np.abs(v / np.linalg.norm(v))
    return ", ".join(str(b + 1) for b in np.argsort(v)[::-1][:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dc.tif")
    ap.add_argument("--project", default="data/dctest.project")
    ap.add_argument("--out", default="results/part3")
    ap.add_argument("--max-features", type=int, default=15)
    ap.add_argument("--map-features", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()

    d = prepare(a.data, a.project, a.seed)
    cube, x_tr, y_tr, x_te, y_te = d["cube"], d["x_tr"], d["y_tr"], d["x_te"], d["y_te"]
    sub, sub_info = d["sub"], d["sub_info"]
    flat = cube.reshape(-1, cube.shape[2])
    rgb = stretch_rgb(cube)
    print(f"{len(x_tr):,} training / {len(x_te):,} test pixels, {len(np.unique(sub))} subclasses")

    transforms, eigvals, notes = {}, {}, {}
    ev, w, _ = dafe(x_tr.astype(np.float64), sub)
    transforms["DAFE"], eigvals["DAFE"] = w, ev
    print(f"DAFE done ({time.perf_counter() - t0:.0f}s)")
    ev, w, n_pts = dbfe(x_tr, sub, sub_info, seed=a.seed)
    transforms["DBFE"], eigvals["DBFE"] = w, ev
    notes["DBFE"] = f"{n_pts:,} decision-boundary points"
    print(f"DBFE done, {n_pts} boundary points ({time.perf_counter() - t0:.0f}s)")
    ev, w = nwfe(x_tr, sub, seed=a.seed)
    transforms["NWFE"], eigvals["NWFE"] = w, ev
    print(f"NWFE done ({time.perf_counter() - t0:.0f}s)")

    ks = list(range(1, a.max_features + 1))
    acc, acc_tr, kappa, per_class10 = {}, {}, {}, {}
    for m in METHODS:
        w = transforms[m]
        kmax = min(a.max_features, w.shape[1])
        z_tr, z_te = x_tr @ w[:, :kmax], x_te @ w[:, :kmax]
        acc[m], acc_tr[m], kappa[m] = [], [], []
        for k in ks:
            if k > kmax:
                acc[m].append(np.nan); acc_tr[m].append(np.nan); kappa[m].append(np.nan)
                continue
            ml = QuadraticML().fit(z_tr[:, :k], sub)
            te = accuracy_table(y_te, sub_info[ml.predict(z_te[:, :k])])
            tr = accuracy_table(y_tr, sub_info[ml.predict(z_tr[:, :k])])
            acc[m].append(100 * te["overall"]); acc_tr[m].append(100 * tr["overall"])
            kappa[m].append(te["kappa"])
            if k == a.map_features:
                per_class10[m] = (tr, te)
        print(f"{m}: test accuracy " + " ".join(f"{v:.1f}" for v in acc[m]))

        # thematic + probability results image for k = map_features
        k = a.map_features
        ml = QuadraticML().fit(z_tr[:, :k], sub)
        z_img = flat @ w[:, :k]
        cls = np.empty(len(z_img), dtype=int)
        prob = np.empty(len(z_img))
        for s0 in range(0, len(z_img), 200_000):
            zb = z_img[s0:s0 + 200_000]
            gb = ml.discriminants(zb)
            j = gb.argmax(1)
            maha = -2 * (gb[np.arange(len(j)), j] + 0.5 * np.array(ml.logdet)[j])
            cls[s0:s0 + len(zb)] = ml.classes[j]
            prob[s0:s0 + len(zb)] = chi2.sf(maha, df=k)
        class_map = sub_info[cls].reshape(cube.shape[:2])
        prob_map = prob.reshape(cube.shape[:2])
        np.save(os.path.join(a.out, f"{m}_{k}features_thematic.npy"), class_map.astype(np.int8))
        np.save(os.path.join(a.out, f"{m}_{k}features_probability.npy"), prob_map.astype(np.float32))
        fig_maps(rgb, class_map, prob_map, m, k, acc[m][k - 1], os.path.join(a.out, f"{m}_{k}features_maps.png"))
        fig_eigen(transforms[m], m, os.path.join(a.out, f"{m}_eigenfunctions.png"))
        notes.setdefault(m, "")
        notes[m] += f"; median probability of assigned class {100 * np.median(prob_map):.0f}%"

    fig_accuracy(ks, acc, os.path.join(a.out, "accuracy_vs_features.png"))

    # ---- report
    acc_rows = ["| Features | " + " | ".join(f"{m} test (%)" for m in METHODS) + " |",
                "|" + "---|" * (len(METHODS) + 1)]
    for i, k in enumerate(ks):
        acc_rows.append(f"| {k} | " + " | ".join("–" if np.isnan(acc[m][i]) else f"{acc[m][i]:.2f}"
                                                for m in METHODS) + " |")
    k = a.map_features
    pc = ["| Class | " + " | ".join(f"{m} test (%)" for m in METHODS) + " |", "|" + "---|" * (len(METHODS) + 1)]
    for ci, c in enumerate(CLASSES):
        pc.append(f"| {c} | " + " | ".join(f"{100 * per_class10[m][1]['producer'][ci]:.1f}" for m in METHODS) + " |")
    pc.append("| **Overall** | " + " | ".join(f"**{100 * per_class10[m][1]['overall']:.2f}**" for m in METHODS) + " |")
    pc.append("| Training overall | " + " | ".join(f"{100 * per_class10[m][0]['overall']:.2f}" for m in METHODS) + " |")
    eig_rows = ["| Method | Eigenvalues 1–5 | Bands with largest weights, eigenfunction 1 | eigenfunction 2 |",
                "|---|---|---|---|"]
    for m in METHODS:
        v = eigvals[m][:5]
        eig_rows.append(f"| {m} | {', '.join(f'{x:.3g}' for x in v)} | {top_bands(transforms[m][:, 0])} | "
                        f"{top_bands(transforms[m][:, 1])} |")
    best = {m: (int(np.nanargmax(acc[m])) + 1, np.nanmax(acc[m])) for m in METHODS}
    report = "\n\n".join([
        "# Part 3: DAFE vs DBFE vs NWFE",
        f"Quadratic ML with the Part 1 training statistics ({len(x_tr):,} pixels, {len(np.unique(sub))} "
        f"subclasses) and test fields ({len(x_te):,} pixels).",
        "## Test accuracy vs number of features", "\n".join(acc_rows),
        "Best: " + "; ".join(f"{m} {b[1]:.2f}% with {b[0]} features" for m, b in best.items()),
        f"## Per-class test accuracy with {k} features", "\n".join(pc),
        "## Eigenvalues and eigenfunctions", "\n".join(eig_rows),
        "## Notes", "\n".join(f"- {m}: {notes.get(m, '').lstrip('; ')}" for m in METHODS),
    ])
    with open(os.path.join(a.out, "part3_report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    json.dump({"features": ks, "test_accuracy": acc, "train_accuracy": acc_tr, "test_kappa": kappa,
               "eigenvalues": {m: eigvals[m][:20].tolist() for m in METHODS}},
              open(os.path.join(a.out, "part3_results.json"), "w"), indent=2, default=float)
    print(f"done in {time.perf_counter() - t0:.0f}s -> {a.out}/part3_report.md")


if __name__ == "__main__":
    main()
