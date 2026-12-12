"""Washington DC Mall hyperspectral analysis (Python version of the ECE 577 final project).

  1. Diffusion maps: reduce the image to 3-component vectors
  2. k-means (k = 7) segmentation and thematic map
  3. Treat the k-means classes as truth, draw training/testing pixels, cluster the
     training pixels into 7 clusters with PSO, classify with 1-NN, and report training and
     testing accuracy with confusion matrices and a 7-colour thematic map

Usage:
    python final_project_diffusion_kmeans_pso.py --data data/dc.tif
    python final_project_diffusion_kmeans_pso.py --synthetic        # quick check without the dataset
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from dcmall.classify import label_clusters, one_nn, report, sample_train_test
from dcmall.diffusion_maps import DiffusionMap
from dcmall.io import RGB_BANDS, load_dc, make_synthetic
from dcmall.pso import PSOClustering
from dcmall.viz import plot_confusion, plot_maps, plot_pso_convergence, plot_step1, stretch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dc.tif", help="dc.tif or dc.lan")
    p.add_argument("--synthetic", action="store_true", help="use a fake cube of the same size")
    p.add_argument("--out", default="results")
    p.add_argument("--k", type=int, default=7)
    p.add_argument("--ds-step", type=int, default=10, help="down-sampling step for diffusion maps")
    p.add_argument("--alpha", type=float, default=1.0, help="diffusion-map density normalisation")
    p.add_argument("--kmeans-features", choices=["spectra", "pca", "diffusion"], default="pca",
                   help="features for k-means; pca = the same 10 PCA components PSO and 1-NN use")
    p.add_argument("--kmeans-init", type=int, default=10, help="k-means restarts")
    p.add_argument("--pca", type=int, default=10, help="PCA components used for PSO and 1-NN")
    p.add_argument("--train-frac", type=float, default=0.05)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--particles", type=int, default=30)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--pso-sample", type=int, default=5000,
                   help="training pixels used to score each particle (speed)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def tick(msg, t0):
    print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    timings = {}

    if a.synthetic:
        cube, _ = make_synthetic(seed=a.seed)
        tick("synthetic cube " + str(cube.shape), t0)
    else:
        cube = load_dc(a.data)
        tick(f"loaded {a.data} {cube.shape}", t0)
    rows, cols, bands = cube.shape
    x = cube.reshape(-1, bands)
    x = (x - x.mean(0)) / (x.std(0) + 1e-12)  # per-band z-score
    rgb_idx = [min(b, bands) - 1 for b in RGB_BANDS]
    false_rgb = stretch(cube[..., rgb_idx])

    # ---------- 1. diffusion maps ----------
    s = time.perf_counter()
    small = x.reshape(rows, cols, bands)[::a.ds_step, ::a.ds_step]
    sr, sc = small.shape[:2]
    dm = DiffusionMap(n_components=3, alpha=a.alpha).fit(small.reshape(-1, bands))
    tick(f"diffusion map on {sr}x{sc} = {sr * sc} pixels, eigenvalues {np.round(dm.eigenvalues_, 4)}", t0)
    dm_full = dm.transform(x).reshape(rows, cols, 3)
    timings["diffusion_maps_s"] = time.perf_counter() - s
    tick("Nystrom extension to all pixels done", t0)
    np.save(os.path.join(a.out, "diffusion_components.npy"), dm_full.astype(np.float32))

    # ---------- 2. k-means ----------
    s = time.perf_counter()
    feats = {"spectra": lambda: x, "diffusion": lambda: dm_full.reshape(-1, 3),
             "pca": lambda: PCA(a.pca, random_state=a.seed).fit_transform(x)}[a.kmeans_features]()
    km = KMeans(n_clusters=a.k, n_init=a.kmeans_init, random_state=a.seed).fit(feats)
    order = np.argsort(-np.bincount(km.labels_, minlength=a.k))  # class 1 = largest cluster
    relabel = np.empty(a.k, dtype=int); relabel[order] = np.arange(a.k)
    km_labels = relabel[km.labels_]
    km_map = km_labels.reshape(rows, cols)
    timings["kmeans_s"] = time.perf_counter() - s
    sizes = np.bincount(km_labels, minlength=a.k)
    tick(f"k-means k={a.k} on {a.kmeans_features}: sizes {sizes.tolist()}", t0)
    np.save(os.path.join(a.out, "kmeans_labels.npy"), km_map.astype(np.int8))

    plot_step1(false_rgb[::a.ds_step, ::a.ds_step], stretch(dm_full), dm.embedding_,
               km_map[::a.ds_step, ::a.ds_step].ravel(), a.k, os.path.join(a.out, "step1_diffusion_maps.png"))

    # ---------- 3. PSO clustering + 1-NN ----------
    s = time.perf_counter()
    z = PCA(a.pca, random_state=a.seed).fit_transform(x)
    tr, te = sample_train_test(km_map, a.train_frac, a.test_frac, a.seed)
    rng = np.random.default_rng(a.seed)
    fit_idx = tr if len(tr) <= a.pso_sample else rng.choice(tr, a.pso_sample, replace=False)
    pso = PSOClustering(n_clusters=a.k, n_particles=a.particles, n_iter=a.iters, seed=a.seed).fit(z[fit_idx])
    mapping = label_clusters(pso.predict(z[tr]), km_labels[tr], a.k)
    prototypes, proto_labels = pso.cluster_centers_, mapping[np.arange(a.k)]
    timings["pso_s"] = time.perf_counter() - s
    tick(f"PSO: {a.particles} particles x {a.iters} iterations, cost {pso.cost_:.4f}", t0)

    # 1-NN against the 7 labelled PSO cluster centres
    pred_tr = one_nn(prototypes, proto_labels, z[tr])
    pred_te = one_nn(prototypes, proto_labels, z[te])
    pso_map = one_nn(prototypes, proto_labels, z).reshape(rows, cols)
    rep_tr, rep_te = report(km_labels[tr], pred_tr, a.k), report(km_labels[te], pred_te, a.k)
    # Baseline: 1-NN against every training pixel (knnclassify with the raw training set)
    s2 = time.perf_counter()
    rep_raw = report(km_labels[te], one_nn(z[tr], km_labels[tr], z[te]), a.k)
    timings["one_nn_raw_s"] = time.perf_counter() - s2
    tick(f"PSO+1-NN  train acc {rep_tr['accuracy'] * 100:.2f}%  test acc {rep_te['accuracy'] * 100:.2f}%  "
         f"| 1-NN on raw training pixels test acc {rep_raw['accuracy'] * 100:.2f}%", t0)

    plot_maps(false_rgb, km_map, pso_map, a.k, os.path.join(a.out, "step2_3_thematic_maps.png"),
              acc=rep_te["accuracy"])
    plot_confusion(rep_tr["confusion_matrix"], f"Training confusion matrix (n = {rep_tr['n']:,})",
                   os.path.join(a.out, "confusion_train.png"))
    plot_confusion(rep_te["confusion_matrix"], f"Testing confusion matrix (n = {rep_te['n']:,})",
                   os.path.join(a.out, "confusion_test.png"))
    plot_pso_convergence(pso.history_, os.path.join(a.out, "pso_convergence.png"))
    for name, r in (("train", rep_tr), ("test", rep_te)):
        np.savetxt(os.path.join(a.out, f"confusion_{name}.csv"), np.array(r["confusion_matrix"]),
                   fmt="%d", delimiter=",")

    out = {
        "data": "synthetic" if a.synthetic else a.data, "shape": [rows, cols, bands],
        "config": vars(a), "timings_s": timings,
        "diffusion_eigenvalues": dm.eigenvalues_.tolist(), "diffusion_epsilon": dm.epsilon,
        "kmeans_class_sizes": sizes.tolist(),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "pso_final_cost": pso.cost_,
        "pso_1nn_train": rep_tr, "pso_1nn_test": rep_te, "raw_1nn_test": rep_raw,
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    lines = [
        "# DC Mall results", "",
        f"- Data: {out['data']} {rows} x {cols} x {bands}",
        f"- Diffusion maps on every {a.ds_step}th pixel ({sr * sc} pixels), alpha = {a.alpha}, "
        f"eigenvalues {', '.join(f'{v:.4f}' for v in dm.eigenvalues_)}",
        f"- k-means (k = {a.k}) on {a.kmeans_features}; class sizes: "
        + ", ".join(f"{i + 1}: {n:,}" for i, n in enumerate(sizes)),
        f"- Training pixels {len(tr):,} ({a.train_frac:.0%} per class), testing pixels {len(te):,} "
        f"({a.test_frac:.0%} per class); PSO and 1-NN on {a.pca} PCA components", "",
        "| Method | Train accuracy | Test accuracy | Test kappa |", "|---|---|---|---|",
        f"| PSO (7 clusters) + 1-NN | {rep_tr['accuracy'] * 100:.2f}% | {rep_te['accuracy'] * 100:.2f}% | "
        f"{rep_te['kappa']:.4f} |",
        f"| 1-NN on raw training pixels (baseline) | — | {rep_raw['accuracy'] * 100:.2f}% | {rep_raw['kappa']:.4f} |",
        "", "| Step | Time (s) |", "|---|---|",
    ] + [f"| {k.replace('_s', '').replace('_', ' ')} | {v:.1f} |" for k, v in timings.items()]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    tick("done", t0)


if __name__ == "__main__":
    main()
