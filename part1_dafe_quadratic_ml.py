"""
Hyperspectral Data Analysis Project - Part 1
Quadratic maximum likelihood classification of the Washington DC Mall image with
DAFE (Discriminant Analysis Feature Extraction), following the MultiSpec procedure.

Information classes: Roofs, Street, Path, Grass, Trees, Water, Shadow.
Test fields come from dctest.project (60 fields); training fields are defined below
and never touch a test field.

Report items produced (results/part1/):
  1. thematic map(s) + tables of training and test accuracy per information class
  2. the information classes and the spectral subclasses that form them
  3. the training-field selection procedure (figure + field table)
  4. comparison of results for different numbers of DAFE features

Usage:
    python part1_dafe_quadratic_ml.py --data data/dc.tif --project data/dctest.project
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------------------
# Classes and training fields
# ----------------------------------------------------------------------------------
CLASSES = ["Roof", "Street", "Path", "Grass", "Trees", "Water", "Shadow"]
CLASS_COLORS = ["#ec4647", "#9c9c9c", "#f2a600", "#00b894", "#008a17", "#257de0", "#191919"]

# Training fields: (name, class, first line, last line, first column, last column).
# 1-based and inclusive, the same convention MultiSpec uses for line/column.
# Chosen by visual interpretation of the colour-IR image (bands 60/27/17), spread over
# the whole flight line, kept away from all test fields, and checked for spectral
# homogeneity (brightness variation and NDVI). Shadow fields are 2-pixel-wide strips
# along building walls where every pixel is dark (mean brightness < 1100) but not water.
TRAINING_FIELDS = [
    # Roofs: white, brown, light/pink, cyan (Capitol area) and grey roofs
    ("R1", "Roof", 518, 538, 9, 13),
    ("R2", "Roof", 575, 600, 23, 27),
    ("R4", "Roof", 570, 610, 263, 267),
    ("R5", "Roof", 585, 610, 207, 212),
    ("R6", "Roof", 1012, 1025, 55, 75),
    ("R7", "Roof", 1163, 1172, 153, 162),
    ("R8", "Roof", 1158, 1170, 125, 140),
    ("R10", "Roof", 599, 602, 52, 84),
    # Streets: 15th Street (vertical) and Constitution Avenue (horizontal)
    ("S1", "Street", 430, 490, 250, 254),
    ("S2", "Street", 545, 546, 150, 200),
    ("S3", "Street", 815, 820, 140, 175),
    # Gravel paths down the Mall centre
    ("P1", "Path", 650, 720, 172, 173),
    ("P3", "Path", 880, 930, 177, 178),
    ("P4", "Path", 705, 707, 152, 168),   # cross paths over the Mall lawn
    ("P5", "Path", 872, 874, 152, 168),
    # Grass: Constitution Gardens, Monument grounds, Mall lawn, Capitol lawn
    ("G1", "Grass", 165, 185, 208, 225),
    ("G2", "Grass", 362, 377, 188, 203),
    ("G3", "Grass", 775, 800, 157, 168),
    ("G4", "Grass", 1100, 1115, 160, 175),
    # Trees
    ("T1", "Trees", 110, 130, 178, 192),
    ("T2", "Trees", 408, 420, 63, 72),
    ("T3", "Trees", 1110, 1125, 255, 270),
    ("T4", "Trees", 1200, 1215, 190, 205),
    # Water: Reflecting Pool, Constitution Gardens pond, Tidal Basin, Potomac, Capitol pool
    ("W1", "Water", 140, 170, 151, 157),
    ("W2", "Water", 270, 285, 205, 220),
    ("W3", "Water", 290, 310, 10, 25),
    ("W4", "Water", 5, 30, 2, 15),
    ("W5", "Water", 1030, 1050, 163, 178),
    # Shadow strips along building walls
    ("SH1", "Shadow", 680, 737, 81, 82),
    ("SH2", "Shadow", 946, 1000, 7, 8),
    ("SH3", "Shadow", 772, 815, 83, 84),
    ("SH4", "Shadow", 1011, 1044, 32, 33),
    ("SH5", "Shadow", 603, 604, 51, 82),
    ("SH6", "Shadow", 617, 647, 34, 35),
    ("SH7", "Shadow", 515, 542, 5, 6),
]

# Number of spectral subclasses per information class (found by clustering the
# training pixels of each class). 19 subclasses allow up to 18 DAFE features.
N_SUBCLASSES = {"Roof": 5, "Street": 2, "Path": 2, "Grass": 3, "Trees": 2, "Water": 3, "Shadow": 2}
MIN_SUBCLASS_PIXELS = 30

RGB_BANDS = (60, 27, 17)  # 1-based, as in the project brief


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
def load_cube(path: str) -> np.ndarray:
    """dc.tif -> float32 array (lines, columns, bands) = (1280, 307, 191)."""
    import tifffile

    cube = tifffile.imread(path)
    band_axis = cube.shape.index(191) if 191 in cube.shape else int(np.argmin(cube.shape))
    return np.ascontiguousarray(np.moveaxis(cube, band_axis, -1), dtype=np.float32)


def read_test_fields(project_path: str):
    """Parse the rectangular test fields of a MultiSpec .project file.
    Returns a list of (field name, class index 0..6, l1, l2, c1, c2), 1-based inclusive."""
    txt = open(project_path, encoding="latin-1").read()
    pat = (r"F1\s+\d+\s+(Field \d+)\s+2\s+(\d+)\s+2\s+1\s+(\d+)\s+0\s+0\s+0\s+"
           r"V1\s+(\d+)\s+(\d+)\s+V1\s+(\d+)\s+(\d+)")
    fields = []
    for name, cls, npix, l1, c1, l2, c2 in re.findall(pat, txt):
        l1, c1, l2, c2 = int(l1), int(c1), int(l2), int(c2)
        assert (l2 - l1 + 1) * (c2 - c1 + 1) == int(npix), f"{name}: size mismatch"
        fields.append((name, int(cls) - 1, l1, l2, c1, c2))
    return fields


def field_mask(shape, fields, with_class=False):
    """Label image: 0 = none, k+1 = class k (or field index + 1)."""
    m = np.zeros(shape[:2], dtype=np.int16)
    for i, f in enumerate(fields):
        cls, l1, l2, c1, c2 = (CLASSES.index(f[1]) if isinstance(f[1], str) else f[1]), *f[2:]
        m[l1 - 1:l2, c1 - 1:c2] = (cls if with_class else i) + 1
    return m


def training_pixels(cube, fields):
    xs, ys, fid = [], [], []
    for i, (name, cls, l1, l2, c1, c2) in enumerate(fields):
        block = cube[l1 - 1:l2, c1 - 1:c2].reshape(-1, cube.shape[2])
        xs.append(block)
        ys.append(np.full(len(block), CLASSES.index(cls)))
        fid.append(np.full(len(block), i))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(fid)


def test_pixels(cube, fields):
    xs, ys = [], []
    for name, cls, l1, l2, c1, c2 in fields:
        block = cube[l1 - 1:l2, c1 - 1:c2].reshape(-1, cube.shape[2])
        xs.append(block)
        ys.append(np.full(len(block), cls))
    return np.vstack(xs), np.concatenate(ys)


# ----------------------------------------------------------------------------------
# Spectral subclasses
# ----------------------------------------------------------------------------------
def make_subclasses(x, y, seed=0):
    """Cluster each information class into spectral subclasses (k-means on the first
    PCA components of that class). Returns subclass label per pixel, the information
    class of every subclass, and subclass names."""
    sub = np.empty(len(y), dtype=int)
    sub_info, names = [], []
    for ci, cname in enumerate(CLASSES):
        idx = np.flatnonzero(y == ci)
        k = N_SUBCLASSES[cname]
        while k > 1:
            z = PCA(n_components=min(10, len(idx) - 1), random_state=seed).fit_transform(x[idx])
            lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(z)
            if np.bincount(lab).min() >= MIN_SUBCLASS_PIXELS:
                break
            k -= 1
        if k == 1:
            lab = np.zeros(len(idx), dtype=int)
        # order subclasses by mean brightness so names are stable (1 = darkest)
        order = np.argsort([x[idx][lab == j].mean() for j in range(k)])
        for new, old in enumerate(order):
            sub[idx[lab == old]] = len(sub_info)
            sub_info.append(ci)
            names.append(f"{cname}-{new + 1}" if k > 1 else cname)
    return sub, np.array(sub_info), names


# ----------------------------------------------------------------------------------
# DAFE and quadratic maximum likelihood
# ----------------------------------------------------------------------------------
def dafe(x, sub, reg=1e-6):
    """Discriminant Analysis Feature Extraction (Fisher): maximise between-class over
    within-class scatter of the subclasses. Returns (eigenvalues, transform matrix
    with columns ordered by decreasing eigenvalue, overall mean)."""
    classes = np.unique(sub)
    m0 = np.mean([x[sub == c].mean(0) for c in classes], axis=0)  # equal class weights
    d = x.shape[1]
    sw, sb = np.zeros((d, d)), np.zeros((d, d))
    for c in classes:
        xc = x[sub == c].astype(np.float64)
        mc = xc.mean(0)
        sw += np.cov(xc, rowvar=False)
        sb += np.outer(mc - m0, mc - m0)
    sw /= len(classes)
    sb /= len(classes)
    sw += reg * np.trace(sw) / d * np.eye(d)
    vals, vecs = eigh(sb, sw)
    order = np.argsort(vals)[::-1][: len(classes) - 1]
    return vals[order], vecs[:, order], m0


class QuadraticML:
    """Gaussian maximum likelihood with a full covariance matrix per subclass and
    equal prior probabilities (MultiSpec's default)."""

    def fit(self, z, sub):
        self.classes = np.unique(sub)
        self.means, self.inv, self.logdet = [], [], []
        for c in self.classes:
            zc = z[sub == c]
            cov = np.atleast_2d(np.cov(zc, rowvar=False))
            cov += 1e-9 * np.trace(cov) / len(cov) * np.eye(len(cov))
            sign, logdet = np.linalg.slogdet(cov)
            self.means.append(zc.mean(0))
            self.inv.append(np.linalg.inv(cov))
            self.logdet.append(logdet)
        return self

    def discriminants(self, z):
        g = np.empty((len(z), len(self.classes)))
        for j in range(len(self.classes)):
            dz = z - self.means[j]
            g[:, j] = -0.5 * self.logdet[j] - 0.5 * np.einsum("ij,jk,ik->i", dz, self.inv[j], dz)
        return g

    def predict(self, z, chunk=200_000):
        out = np.empty(len(z), dtype=int)
        for s in range(0, len(z), chunk):
            out[s:s + chunk] = self.classes[self.discriminants(z[s:s + chunk]).argmax(1)]
        return out


# ----------------------------------------------------------------------------------
# Accuracy
# ----------------------------------------------------------------------------------
def accuracy_table(y_true, y_pred, n=len(CLASSES)):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        producer = np.diag(cm) / cm.sum(1)
        user = np.diag(cm) / cm.sum(0)
    total = cm.sum()
    oa = np.trace(cm) / total
    pe = (cm.sum(0) * cm.sum(1)).sum() / total ** 2
    return {"confusion": cm, "producer": producer, "user": user, "overall": oa,
            "kappa": (oa - pe) / (1 - pe)}


def cm_markdown(cm, title):
    head = "| Reference \\ Classified | " + " | ".join(CLASSES) + " | Total | Accuracy (%) |"
    lines = [f"**{title}**", "", head, "|" + "---|" * (len(CLASSES) + 3)]
    for i, c in enumerate(CLASSES):
        row = cm[i]
        acc = 100 * row[i] / row.sum() if row.sum() else float("nan")
        lines.append(f"| {c} | " + " | ".join(f"{v:,}" for v in row) + f" | {row.sum():,} | {acc:.1f} |")
    lines.append("| **Total** | " + " | ".join(f"{v:,}" for v in cm.sum(0)) + f" | {cm.sum():,} | |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------
def stretch_rgb(cube):
    rgb = cube[..., [b - 1 for b in RGB_BANDS]].astype(np.float64)
    for i in range(3):
        lo, hi = np.percentile(rgb[..., i], (2, 98))
        rgb[..., i] = np.clip((rgb[..., i] - lo) / (hi - lo), 0, 1)
    return rgb


def fig_fields(rgb, train_fields, test_fields, path):
    h = rgb.shape[0]
    parts = [(1, h // 2), (h // 2 + 1, h)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 12.8))
    for ax, (r0, r1) in zip(axes, parts):
        ax.imshow(rgb[r0 - 1:r1], extent=(0.5, rgb.shape[1] + 0.5, r1 + 0.5, r0 - 0.5), interpolation="nearest")
        for name, cls, l1, l2, c1, c2 in test_fields:
            if l2 >= r0 and l1 <= r1:
                ax.add_patch(Rectangle((c1 - .5, l1 - .5), c2 - c1 + 1, l2 - l1 + 1, fill=False,
                                       ec=CLASS_COLORS[cls] if cls != 6 else "#ee7fac", lw=1.2))
        for name, cls, l1, l2, c1, c2 in train_fields:
            if l2 >= r0 and l1 <= r1:
                ax.add_patch(Rectangle((c1 - .5, l1 - .5), c2 - c1 + 1, l2 - l1 + 1, fill=False,
                                       ec="white", lw=1.6, ls="--"))
                ax.text(c2 + 2, (l1 + l2) / 2, name, color="white", fontsize=7, va="center")
        ax.set_yticks([t for t in range(0, r1 + 1, 50) if t >= r0])
        ax.set_ylim(r1 + 0.5, r0 - 0.5)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("Line"); ax.set_xlabel("Column")
    handles = [Patch(fill=False, ec="white", ls="--", label="Training field")] + [
        Patch(fill=False, ec=(c if i != 6 else "#ee7fac"), label=f"Test: {n}")
        for i, (n, c) in enumerate(zip(CLASSES, CLASS_COLORS))]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=9,
               facecolor="#3d3d3d", labelcolor="white", edgecolor="none")
    fig.suptitle("Training fields (dashed white) and test fields (coloured by class)", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_thematic(rgb, class_map, path, title):
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 2, figsize=(9, 18))
    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title("Colour IR (bands 60/27/17)", loc="left", fontsize=11)
    axes[1].imshow(class_map, cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=6.5, interpolation="nearest")
    axes[1].set_title(title, loc="left", fontsize=11)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    counts = np.bincount(class_map.ravel(), minlength=7)
    handles = [Patch(facecolor=c, label=f"{n} ({100 * k / counts.sum():.1f}%)")
               for n, c, k in zip(CLASSES, CLASS_COLORS, counts)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_feature_comparison(ks, tr, te, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ks, tr, color="#257de0", lw=2, marker="o", ms=5, label="Training")
    ax.plot(ks, te, color="#f47230", lw=2, marker="o", ms=5, label="Test")
    best = int(np.argmax(te))
    ax.annotate(f"best test {te[best]:.1f}% ({ks[best]} features)", (ks[best], te[best]),
                xytext=(0, -28), textcoords="offset points", ha="center", fontsize=9, color="#191919",
                arrowprops=dict(arrowstyle="-", color="#666666"))
    ax.set_xlabel("Number of DAFE features", color="#666666")
    ax.set_ylabel("Overall accuracy (%)", color="#666666")
    ax.set_title("Quadratic ML accuracy vs number of DAFE features", loc="left", fontsize=11)
    ax.set_xticks(ks)
    ax.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def prepare(data_path, project_path, seed=0):
    """Everything Parts 2 and 3 reuse: cube, fields, training/test pixels, subclasses."""
    cube = load_cube(data_path)
    test_fields = read_test_fields(project_path)
    test_lab = field_mask(cube.shape, test_fields, with_class=True)
    for f in TRAINING_FIELDS:
        n = (test_lab[f[2] - 1:f[3], f[4] - 1:f[5]] > 0).sum()
        if n:
            raise ValueError(f"training field {f[0]} overlaps {n} test pixels")
    x_tr, y_tr, fid = training_pixels(cube, TRAINING_FIELDS)
    x_te, y_te = test_pixels(cube, test_fields)
    sub, sub_info, sub_names = make_subclasses(x_tr, y_tr, seed)
    return dict(cube=cube, test_fields=test_fields, x_tr=x_tr, y_tr=y_tr, fid=fid,
                x_te=x_te, y_te=y_te, sub=sub, sub_info=sub_info, sub_names=sub_names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dc.tif")
    ap.add_argument("--project", default="data/dctest.project")
    ap.add_argument("--out", default="results/part1")
    ap.add_argument("--map-features", type=int, nargs="+", default=[5, 10],
                    help="numbers of DAFE features for which to save a thematic map")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()

    d = prepare(a.data, a.project, a.seed)
    cube, x_tr, y_tr, x_te, y_te = d["cube"], d["x_tr"], d["y_tr"], d["x_te"], d["y_te"]
    sub, sub_info, sub_names = d["sub"], d["sub_info"], d["sub_names"]
    print(f"cube {cube.shape}; {len(TRAINING_FIELDS)} training fields, {len(x_tr):,} training pixels; "
          f"{len(d['test_fields'])} test fields, {len(x_te):,} test pixels; "
          f"{len(sub_names)} subclasses ({time.perf_counter() - t0:.0f}s)")

    # ---- item 2: information classes and spectral subclasses
    rows = ["| Information class | Training fields | Training pixels | Spectral subclasses (pixels) |",
            "|---|---|---|---|"]
    for ci, c in enumerate(CLASSES):
        flds = [f[0] for f in TRAINING_FIELDS if f[1] == c]
        subs = [f"{sub_names[j]} ({(sub == j).sum()})" for j in np.flatnonzero(sub_info == ci)]
        rows.append(f"| {c} | {', '.join(flds)} | {(y_tr == ci).sum():,} | {', '.join(subs)} |")
    subclass_md = "\n".join(rows)

    # ---- DAFE on the subclasses, then quadratic ML for 1..max features
    eigvals, w, m0 = dafe(x_tr.astype(np.float64), sub)
    z_tr, z_te = (x_tr - m0) @ w, (x_te - m0) @ w
    ks = list(range(1, w.shape[1] + 1))
    res = {}
    for k in ks:
        ml = QuadraticML().fit(z_tr[:, :k], sub)
        p_tr = sub_info[ml.predict(z_tr[:, :k])]
        p_te = sub_info[ml.predict(z_te[:, :k])]
        res[k] = (accuracy_table(y_tr, p_tr), accuracy_table(y_te, p_te))
        print(f"  {k:2d} DAFE features: training {100 * res[k][0]['overall']:.2f}%  "
              f"test {100 * res[k][1]['overall']:.2f}%  (kappa {res[k][1]['kappa']:.3f})")
    tr_acc = [100 * res[k][0]["overall"] for k in ks]
    te_acc = [100 * res[k][1]["overall"] for k in ks]
    fig_feature_comparison(ks, tr_acc, te_acc, os.path.join(a.out, "dafe_features_vs_accuracy.png"))

    # ---- item 1: thematic maps for chosen numbers of features
    rgb = stretch_rgb(cube)
    fig_fields(rgb, TRAINING_FIELDS, d["test_fields"], os.path.join(a.out, "training_and_test_fields.png"))
    flat = cube.reshape(-1, cube.shape[2])
    tables = []
    for k in [k for k in a.map_features if k in res]:
        ml = QuadraticML().fit(z_tr[:, :k], sub)
        cmap_ = sub_info[ml.predict(((flat - m0) @ w[:, :k]))].reshape(cube.shape[:2])
        np.save(os.path.join(a.out, f"thematic_map_{k}features.npy"), cmap_.astype(np.int8))
        fig_thematic(rgb, cmap_, os.path.join(a.out, f"thematic_map_{k}features.png"),
                     f"Quadratic ML, {k} DAFE features\n(test accuracy {te_acc[k - 1]:.1f}%)")
        tr, te = res[k]
        tables.append(f"### {k} DAFE features\n\n"
                      "| Class | Training accuracy (%) | Test accuracy (%) | Test pixels |\n|---|---|---|---|\n"
                      + "\n".join(f"| {c} | {100 * tr['producer'][i]:.1f} | {100 * te['producer'][i]:.1f} | "
                                  f"{te['confusion'][i].sum():,} |" for i, c in enumerate(CLASSES))
                      + f"\n| **Overall** | **{100 * tr['overall']:.2f}** | **{100 * te['overall']:.2f}** | "
                        f"{te['confusion'].sum():,} |\n| Kappa | {tr['kappa']:.3f} | {te['kappa']:.3f} | |\n\n"
                      + cm_markdown(tr["confusion"], "Training confusion matrix") + "\n\n"
                      + cm_markdown(te["confusion"], "Test confusion matrix"))

    # ---- item 3: training-field table
    field_rows = ["| Field | Class | Lines | Columns | Pixels |", "|---|---|---|---|---|"] + [
        f"| {n} | {c} | {l1}–{l2} | {c1}–{c2} | {(l2 - l1 + 1) * (c2 - c1 + 1)} |"
        for n, c, l1, l2, c1, c2 in TRAINING_FIELDS]

    # ---- item 4: feature comparison table
    comp = ["| DAFE features | Training (%) | Test (%) | Test kappa |", "|---|---|---|---|"] + [
        f"| {k} | {tr_acc[k - 1]:.2f} | {te_acc[k - 1]:.2f} | {res[k][1]['kappa']:.3f} |" for k in ks]

    report = "\n\n".join([
        "# Part 1: DAFE + quadratic maximum likelihood",
        f"Image {cube.shape[0]} lines × {cube.shape[1]} columns × {cube.shape[2]} bands. "
        f"{len(TRAINING_FIELDS)} training fields ({len(x_tr):,} pixels); "
        f"{len(d['test_fields'])} test fields from dctest.project ({len(x_te):,} pixels). "
        f"DAFE computed on {len(sub_names)} spectral subclasses (up to {len(ks)} features); "
        "equal prior probabilities.",
        "## Information classes and spectral subclasses", subclass_md,
        "## Training fields", "\n".join(field_rows),
        "## Accuracy vs number of DAFE features", "\n".join(comp),
        "## Accuracy tables", "\n\n".join(tables),
        "## DAFE eigenvalues", ", ".join(f"{v:.3g}" for v in eigvals),
    ])
    with open(os.path.join(a.out, "part1_report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    json.dump({"features": ks, "train_accuracy": tr_acc, "test_accuracy": te_acc,
               "test_kappa": [res[k][1]["kappa"] for k in ks], "subclasses": sub_names,
               "dafe_eigenvalues": eigvals.tolist()},
              open(os.path.join(a.out, "part1_results.json"), "w"), indent=2)
    print(f"done in {time.perf_counter() - t0:.0f}s -> {a.out}/part1_report.md")


if __name__ == "__main__":
    main()
