"""
Hyperspectral Data Analysis Project - Part 2: Algorithms and Training Samples

Fills the Part 2 table: six classifiers x three ways of estimating class statistics,
for (1) the baseline training set of Part 1 and (2) a reduced "1 pixel per training
field" set (upper-left pixel of each field, topped up with neighbours to at least
3 pixels per subclass). Every cell is "training/test" overall accuracy after grouping
spectral subclasses into the 7 information classes.

Classifiers
  Min Dist.        Euclidean distance to the subclass means           (DAFE features)
  Fisher Lin.Disc  Gaussian with one common (pooled) covariance         (DAFE features)
  Quadratic ML     Gaussian with a full covariance per subclass          (DAFE features)
  ECHO             spectral-spatial: 2x2 cells, homogeneous cells merged into objects,
                   each object classified as a whole by ML (simplified Kettig-Landgrebe)
  Corr (SAM)       smallest spectral angle to the subclass mean          (191 bands)
  Matched Filter   constrained energy minimisation, largest filter output (191 bands)

Statistics
  Standard   sample mean and covariance
  LOOC       leave-one-out covariance estimator (Hoffbeck & Landgrebe 1996): each
             subclass covariance is a mix of its own diagonal, its sample covariance,
             the common covariance and the common diagonal, with the mixing value
             chosen to maximise the leave-one-out likelihood
  Enhanced   statistics enhancement (Shahshahani & Landgrebe 1994): EM iterations that
             add unlabelled image pixels, weighted by their posterior probabilities,
             to the training statistics (started from the LOOC estimates)
  Min Dist., SAM and CEM use means only, so LOOC gives the same result as Standard.

Usage:
    python part2_classifiers_training_size.py --data data/dc.tif --project data/dctest.project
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
from scipy import ndimage

from part1_dafe_quadratic_ml import CLASSES, TRAINING_FIELDS, accuracy_table, dafe, prepare

CLASSIFIERS = ["Min Dist.", "Fisher Lin. Disc", "Quadratic ML", "ECHO", "Corr (SAM)", "Matched Filter (CEM)"]
ESTIMATORS = ["Standard", "LOOC", "Enhanced"]
SINGULAR = "singular"


# ----------------------------------------------------------------------------------
# 1-pixel-per-field training set
# ----------------------------------------------------------------------------------
def one_pixel_training_set(fid, sub, min_per_sub=3):
    """Indices into the baseline training pixels: the upper-left pixel of every field
    (training pixels are stored field by field in row order, so it is the first pixel
    of each field), plus following pixels of the same subclass until every subclass
    has at least `min_per_sub` pixels."""
    firsts = np.array([np.flatnonzero(fid == f)[0] for f in range(len(TRAINING_FIELDS))])
    chosen = set(firsts.tolist())
    for s in np.unique(sub):
        have = [i for i in chosen if sub[i] == s]
        if len(have) >= min_per_sub:
            continue
        # neighbours: next pixels of the same subclass in the fields that already supply
        # this subclass, otherwise in the first field that contains it
        fields = sorted({fid[i] for i in have}) or [fid[np.flatnonzero(sub == s)[0]]]
        for f in fields:
            for i in np.flatnonzero((fid == f) & (sub == s)):
                if len(have) >= min_per_sub:
                    break
                if i not in chosen:
                    chosen.add(i)
                    have.append(i)
    return np.array(sorted(chosen))


# ----------------------------------------------------------------------------------
# Class statistics: standard, LOOC, enhanced
# ----------------------------------------------------------------------------------
def standard_stats(z, sub, n_sub):
    means, covs, ns = [], [], []
    for s in range(n_sub):
        zs = z[sub == s]
        means.append(zs.mean(0))
        covs.append(np.cov(zs, rowvar=False) if len(zs) > 1 else np.zeros((z.shape[1],) * 2))
        ns.append(len(zs))
    return np.array(means), np.array(covs), np.array(ns)


def looc_stats(z, sub, n_sub, grid=np.linspace(0, 3, 13)):
    """Leave-one-out covariance estimator (Hoffbeck & Landgrebe, 1996)."""
    means, covs, ns = standard_stats(z, sub, n_sub)
    d = z.shape[1]
    common = covs.mean(0)
    common_diag = np.diag(np.diag(common))
    out, alphas = np.empty_like(covs), []

    def mix(a, sig, sig_diag):
        if a <= 1:
            return (1 - a) * sig_diag + a * sig
        if a <= 2:
            return (2 - a) * sig + (a - 1) * common
        return (3 - a) * common + (a - 2) * common_diag

    for s in range(n_sub):
        zs = z[sub == s].astype(np.float64)
        n, m = len(zs), means[s]
        if n < 3:  # cannot leave one out: fall back to the common covariance
            out[s], _ = common, alphas.append(2.0)
            continue
        dev = zs - m
        # leave-one-out means and covariances by rank-one downdates
        m_lo = (n * m - zs) / (n - 1)
        c_full = covs[s] * (n - 1)
        outer = np.einsum("ni,nj->nij", dev, dev) * (n / (n - 1))
        sig_lo = (c_full[None] - outer) / (n - 2)
        sd_lo = np.einsum("nii->ni", sig_lo)[:, :, None] * np.eye(d)[None]
        r = zs - m_lo
        best_a, best_ll = 0.0, -np.inf
        for a in grid:
            c = mix(a, sig_lo, sd_lo) + 1e-9 * np.eye(d)[None]       # (n, d, d)
            sign, logdet = np.linalg.slogdet(c)
            if (sign <= 0).any():
                continue
            quad = np.einsum("ni,ni->n", r, np.linalg.solve(c, r[:, :, None])[:, :, 0])
            ll = -0.5 * (logdet + quad).sum()
            if ll > best_ll:
                best_a, best_ll = a, ll
        alphas.append(float(best_a))
        out[s] = mix(best_a, covs[s], np.diag(np.diag(covs[s])))
    return means, out, ns, np.array(alphas)


def gaussian_logpdf(z, means, covs):
    g = np.empty((len(z), len(means)))
    for j, (m, c) in enumerate(zip(means, covs)):
        c = c + 1e-9 * np.trace(c) / len(c) * np.eye(len(c))
        sign, logdet = np.linalg.slogdet(c)
        dz = z - m
        g[:, j] = -0.5 * logdet - 0.5 * np.einsum("ij,ij->i", dz @ np.linalg.inv(c), dz)
    return g


def enhanced_stats(z, sub, n_sub, z_unlab, x_tr, x_unlab, init_means, init_covs, n_iter=10):
    """EM statistics enhancement with unlabelled samples (Shahshahani & Landgrebe 1994).
    Training pixels keep weight 1 for their own subclass; unlabelled pixels contribute
    to every subclass with their posterior probability. Also returns enhanced means in
    the original band space (for SAM and CEM)."""
    means, covs = init_means.copy(), init_covs.copy()
    priors = np.full(n_sub, 1.0 / n_sub)
    onehot = np.eye(n_sub)[sub]
    for _ in range(n_iter):
        g = gaussian_logpdf(z_unlab, means, covs) + np.log(priors)
        g -= g.max(1, keepdims=True)
        p = np.exp(g)
        p /= p.sum(1, keepdims=True)
        priors = np.clip(p.mean(0), 1e-6, None)
        priors /= priors.sum()
        w = np.vstack([onehot, p])
        zz = np.vstack([z, z_unlab])
        tot = w.sum(0)
        means = (w.T @ zz) / tot[:, None]
        for j in range(n_sub):
            dz = zz - means[j]
            covs[j] = (dz * w[:, [j]]).T @ dz / tot[j]
    band_means = (np.vstack([onehot, p]).T @ np.vstack([x_tr, x_unlab])) / tot[:, None]
    return means, covs, band_means


# ----------------------------------------------------------------------------------
# Classifiers (all return subclass indices)
# ----------------------------------------------------------------------------------
def is_singular(covs, ns, d, pooled=False):
    if pooled:
        return ns.sum() - len(ns) <= d
    return bool((ns <= d).any())


def min_dist(z, means):
    d2 = (z ** 2).sum(1)[:, None] + (means ** 2).sum(1)[None] - 2 * z @ means.T
    return d2.argmin(1)


def fisher_ld(z, means, covs):
    common = covs.mean(0)
    return gaussian_logpdf(z, means, np.repeat(common[None], len(means), 0)).argmax(1)


def quadratic_ml(z, means, covs):
    return gaussian_logpdf(z, means, covs).argmax(1)


def sam(x, band_means):
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    mn = band_means / np.linalg.norm(band_means, axis=1, keepdims=True)
    return (xn @ mn.T).argmax(1)


def cem(x, band_means, R_inv):
    """Constrained energy minimisation: filter w_j = R^-1 d_j / (d_j' R^-1 d_j), where R
    is the correlation matrix of the image. Each pixel goes to the largest output."""
    num = R_inv @ band_means.T                     # (bands, n_sub)
    w = num / np.einsum("jb,bj->j", band_means, num)[None]
    return (x @ w).argmax(1)


def echo(z_img, shape, means, covs, sub_info, homog_thresh):
    """Simplified ECHO. Image is split into 2x2 cells; a cell is homogeneous when its
    within-cell variance (averaged over features, relative to the average within-class
    variance of the training statistics) is below `homog_thresh`. Adjacent homogeneous
    cells with the same most-likely information class are merged into objects, and
    every object is classified as a whole by the sum of its pixels' log-likelihoods.
    Pixels of non-homogeneous cells are classified one by one (quadratic ML)."""
    H, W = shape
    g = gaussian_logpdf(z_img, means, covs)                       # per pixel, per subclass
    pix = g.argmax(1)
    Hc, Wc = H // 2, W // 2
    zz = z_img.reshape(H, W, -1)[:Hc * 2, :Wc * 2]
    cells = zz.reshape(Hc, 2, Wc, 2, -1).transpose(0, 2, 1, 3, 4).reshape(Hc, Wc, 4, -1)
    ref_var = np.mean([np.trace(c) / len(c) for c in covs])
    homog = cells.var(2, ddof=1).mean(-1) / ref_var < homog_thresh
    gg = g.reshape(H, W, -1)[:Hc * 2, :Wc * 2]
    cell_ll = gg.reshape(Hc, 2, Wc, 2, -1).sum((1, 3))             # (Hc, Wc, n_sub)
    cell_info = sub_info[cell_ll.argmax(-1)]
    obj = np.zeros((Hc, Wc), dtype=np.int64)
    nxt = 1
    for ci in range(len(CLASSES)):
        lab, n = ndimage.label(homog & (cell_info == ci))
        obj[lab > 0] = lab[lab > 0] + nxt - 1
        nxt += n
    obj_ll = np.zeros((nxt, cell_ll.shape[-1]))
    np.add.at(obj_ll, obj.ravel(), cell_ll.reshape(-1, cell_ll.shape[-1]))
    obj_cls = obj_ll.argmax(1)
    out = pix.reshape(H, W).copy()
    cell_cls = np.where(obj > 0, obj_cls[obj], -1)
    full = np.repeat(np.repeat(cell_cls, 2, 0), 2, 1)
    region = out[:Hc * 2, :Wc * 2]
    region[full >= 0] = full[full >= 0]
    return out.ravel(), float(homog.mean())


# ----------------------------------------------------------------------------------
# One training set -> one block of the table
# ----------------------------------------------------------------------------------
def run_block(name, d, idx, k, n_unlab, seed, homog_thresh, R_inv, unlab_idx):
    cube, x_all, y_all = d["cube"], d["x_tr"][idx], d["y_tr"][idx]
    sub_raw, sub_info_all = d["sub"][idx], d["sub_info"]
    present = np.unique(sub_raw)                  # every subclass is kept (>= 3 pixels)
    remap = {s: i for i, s in enumerate(present)}
    sub = np.array([remap[s] for s in sub_raw])
    sub_info = sub_info_all[present]
    n_sub = len(present)

    eigvals, w, m0 = dafe(x_all.astype(np.float64), sub)
    k = min(k, w.shape[1])
    w = w[:, :k]
    flat = cube.reshape(-1, cube.shape[2])
    z_tr = x_all @ w
    z_te = d["x_te"] @ w
    z_img = flat @ w
    x_unlab = flat[unlab_idx]
    z_unlab = z_img[unlab_idx]

    st = standard_stats(z_tr, sub, n_sub)
    lo = looc_stats(z_tr, sub, n_sub)
    en = enhanced_stats(z_tr, sub, n_sub, z_unlab, x_all, x_unlab, lo[0], lo[1])
    band_std = np.array([x_all[sub == s].mean(0) for s in range(n_sub)])
    stats = {
        "Standard": dict(means=st[0], covs=st[1], ns=st[2], band=band_std, can_check=True),
        "LOOC": dict(means=lo[0], covs=lo[1], ns=lo[2], band=band_std, can_check=False),
        "Enhanced": dict(means=en[0], covs=en[1], ns=lo[2], band=en[2], can_check=False),
    }

    def acc(pred_tr, pred_te):
        a_tr = accuracy_table(y_all, sub_info[pred_tr])
        a_te = accuracy_table(d["y_te"], sub_info[pred_te])
        return a_tr, a_te

    test_pos = np.concatenate([
        ((np.arange(l1 - 1, l2)[:, None]) * cube.shape[1] + np.arange(c1 - 1, c2)[None]).ravel()
        for _, _, l1, l2, c1, c2 in d["test_fields"]])
    tr_pos = np.concatenate([
        ((np.arange(l1 - 1, l2)[:, None]) * cube.shape[1] + np.arange(c1 - 1, c2)[None]).ravel()
        for _, _, l1, l2, c1, c2 in TRAINING_FIELDS])[idx]

    table, details = {}, {}
    for est in ESTIMATORS:
        s = stats[est]
        sing_quad = s["can_check"] and is_singular(s["covs"], s["ns"], k)
        sing_pool = s["can_check"] and is_singular(s["covs"], s["ns"], k, pooled=True)
        for clf in CLASSIFIERS:
            t0 = time.perf_counter()
            if clf == "Min Dist.":
                res = acc(min_dist(z_tr, s["means"]), min_dist(z_te, s["means"]))
            elif clf == "Fisher Lin. Disc":
                res = None if sing_pool else acc(fisher_ld(z_tr, s["means"], s["covs"]),
                                                 fisher_ld(z_te, s["means"], s["covs"]))
            elif clf == "Quadratic ML":
                res = None if sing_quad else acc(quadratic_ml(z_tr, s["means"], s["covs"]),
                                                 quadratic_ml(z_te, s["means"], s["covs"]))
            elif clf == "ECHO":
                if sing_quad:
                    res = None
                else:
                    pred_img, frac = echo(z_img, cube.shape[:2], s["means"], s["covs"], sub_info, homog_thresh)
                    res = acc(pred_img[tr_pos], pred_img[test_pos])
            elif clf == "Corr (SAM)":
                res = acc(sam(x_all, s["band"]), sam(d["x_te"], s["band"]))
            else:
                res = acc(cem(x_all, s["band"], R_inv), cem(d["x_te"], s["band"], R_inv))
            table[(est, clf)] = None if res is None else (100 * res[0]["overall"], 100 * res[1]["overall"])
            details[(est, clf)] = res
            cell = SINGULAR if res is None else f"{table[(est, clf)][0]:.0f}/{table[(est, clf)][1]:.0f}"
            print(f"  [{name}] {est:8s} {clf:22s} {cell:>9s}  ({time.perf_counter() - t0:.1f}s)")
    info = dict(n_train=int(len(idx)), n_sub=int(n_sub), k=int(k),
                pixels_per_sub=np.bincount(sub).tolist(), looc_alpha=lo[3].tolist())
    return table, details, info


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dc.tif")
    ap.add_argument("--project", default="data/dctest.project")
    ap.add_argument("--out", default="results/part2")
    ap.add_argument("--features", type=int, default=10, help="DAFE features (as in Part 1)")
    ap.add_argument("--unlabelled", type=int, default=20000, help="unlabelled pixels for Enhanced")
    ap.add_argument("--echo-threshold", type=float, default=1.0, help="ECHO cell homogeneity threshold")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()

    d = prepare(a.data, a.project, a.seed)
    cube = d["cube"]
    flat = cube.reshape(-1, cube.shape[2]).astype(np.float64)
    rng = np.random.default_rng(a.seed)
    unlab_idx = rng.choice(len(flat), a.unlabelled, replace=False)
    samp = flat[rng.choice(len(flat), 50000, replace=False)]
    R = samp.T @ samp / len(samp)                 # image correlation matrix for CEM
    R_inv = np.linalg.inv(R + 1e-6 * np.trace(R) / len(R) * np.eye(len(R)))

    base_idx = np.arange(len(d["y_tr"]))
    one_idx = one_pixel_training_set(d["fid"], d["sub"])
    print(f"baseline: {len(base_idx):,} training pixels; 1-pixel set: {len(one_idx)} pixels "
          f"({time.perf_counter() - t0:.0f}s)")

    blocks = {}
    for name, idx in (("Baseline", base_idx), ("1 Pixel/Training Field", one_idx)):
        blocks[name] = run_block(name, d, idx, a.features, a.unlabelled, a.seed, a.echo_threshold,
                                 R_inv, unlab_idx)

    # ---- the table in the layout of the assignment
    hdr = "| Classifier | " + " | ".join(CLASSIFIERS) + " |"
    lines = [hdr, "|" + "---|" * (len(CLASSIFIERS) + 1)]
    for bi, (name, (table, _, info)) in enumerate(blocks.items()):
        label = (f"**Baseline** ({info['n_train']:,} pixels, ~{info['n_train'] // len(CLASSES)} per class)"
                 if bi == 0 else f"**1 Pixel/Training Field** ({info['n_train']} pixels)")
        lines.append(f"| {label} |" + " |" * len(CLASSIFIERS))
        for est in ESTIMATORS:
            row = [SINGULAR if table[(est, c)] is None else f"{table[(est, c)][0]:.0f}/{table[(est, c)][1]:.0f}"
                   for c in CLASSIFIERS]
            prefix = f"{bi + 1}. Standard" if est == "Standard" else est
            lines.append(f"| {prefix} | " + " | ".join(row) + " |")
    table_md = "\n".join(lines)

    # ---- per-class test accuracy for the baseline standard classifiers
    per_class = ["| Classifier (baseline, Standard) | " + " | ".join(CLASSES) + " |",
                 "|" + "---|" * (len(CLASSES) + 1)]
    for c in CLASSIFIERS:
        r = blocks["Baseline"][1][("Standard", c)]
        if r is not None:
            per_class.append(f"| {c} | " + " | ".join(f"{100 * v:.0f}" for v in r[1]["producer"]) + " |")

    info_lines = []
    for name, (_, _, info) in blocks.items():
        info_lines.append(f"- **{name}**: {info['n_train']:,} training pixels in {info['n_sub']} subclasses "
                          f"(pixels per subclass {min(info['pixels_per_sub'])}–{max(info['pixels_per_sub'])}); "
                          f"{info['k']} DAFE features recomputed from this set; "
                          f"LOOC mixing values {', '.join(f'{v:g}' for v in info['looc_alpha'])}")

    report = "\n\n".join([
        "# Part 2: Algorithms and training samples",
        "Entries are overall accuracy **training/test** (%) after grouping subclasses into the 7 information "
        f"classes. Test set: {len(d['y_te']):,} pixels in {len(d['test_fields'])} test fields. "
        f"\"{SINGULAR}\" = covariance matrices cannot be inverted (a subclass has no more pixels than features).",
        table_md,
        "\n".join(info_lines),
        "## Per-class test accuracy (%), baseline training set, standard statistics",
        "\n".join(per_class),
        "## Notes",
        "- Min. Dist., Fisher LD, Quadratic ML and ECHO work on the DAFE features; SAM and CEM work on the "
        "original 191 bands. Min. Dist., SAM and CEM use only class means, so LOOC equals Standard for them.\n"
        "- Enhanced statistics: EM with "
        f"{a.unlabelled:,} unlabelled pixels, started from the LOOC estimates (so it also runs when the "
        "standard covariances are singular).\n"
        f"- ECHO: 2x2 cells, homogeneity threshold {a.echo_threshold}.",
    ])
    with open(os.path.join(a.out, "part2_report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    # ---- figure: test accuracy, grouped by classifier
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    colors = {"Standard": "#257de0", "LOOC": "#f47230", "Enhanced": "#00b894"}
    for ax, (name, (table, _, info)) in zip(axes, blocks.items()):
        xpos = np.arange(len(CLASSIFIERS))
        for i, est in enumerate(ESTIMATORS):
            vals = [table[(est, c)][1] if table[(est, c)] else 0 for c in CLASSIFIERS]
            bars = ax.bar(xpos + (i - 1) * 0.27, vals, 0.25, color=colors[est], label=est,
                          edgecolor="white", linewidth=1)
            for b, c in zip(bars, CLASSIFIERS):
                if table[(est, c)] is None:
                    ax.text(b.get_x() + b.get_width() / 2, 2, "singular", rotation=90, ha="center",
                            va="bottom", fontsize=7, color="#666666")
        ax.set_xticks(xpos, [c.replace(" (", "\n(") for c in CLASSIFIERS], fontsize=8)
        ax.set_title(f"{name} ({info['n_train']:,} training pixels)", loc="left", fontsize=11)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)", color="#666666")
    axes[0].set_ylim(0, 100)
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "part2_test_accuracy.png"), dpi=150)
    plt.close(fig)

    json.dump({name: {f"{e} | {c}": v for (e, c), v in table.items()} for name, (table, _, _) in blocks.items()},
              open(os.path.join(a.out, "part2_results.json"), "w"), indent=2)
    print("\n" + table_md + f"\n\ndone in {time.perf_counter() - t0:.0f}s -> {a.out}/part2_report.md")


if __name__ == "__main__":
    main()
