"""Training/testing sample selection (the course's `manualclass` step), 1-NN, and metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier


def sample_train_test(labels: np.ndarray, train_frac: float, test_frac: float, seed: int):
    """Stratified, disjoint random pixel samples from every class (flat indices)."""
    rng = np.random.default_rng(seed)
    flat = labels.ravel()
    tr, te = [], []
    for c in np.unique(flat):
        idx = np.flatnonzero(flat == c)
        rng.shuffle(idx)
        n_tr = max(1, int(round(train_frac * len(idx))))
        n_te = max(1, int(round(test_frac * len(idx))))
        tr.append(idx[:n_tr])
        te.append(idx[n_tr:n_tr + n_te])
    return np.concatenate(tr), np.concatenate(te)


def label_clusters(cluster_ids: np.ndarray, classes: np.ndarray, n: int) -> np.ndarray:
    """Give each of the n PSO clusters one class, one-to-one, maximising agreement with
    the training labels (Hungarian assignment on the contingency table)."""
    table = np.zeros((n, n), dtype=np.int64)
    np.add.at(table, (cluster_ids, classes), 1)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.empty(n, dtype=np.int64)
    mapping[rows] = cols
    return mapping


def one_nn(train_x, train_y, x):
    """1-nearest-neighbour classification (MATLAB knnclassify(x, train_x, train_y, 1))."""
    return KNeighborsClassifier(n_neighbors=1).fit(train_x, train_y).predict(x)


def report(y_true, y_pred, n_classes: int) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.nan_to_num(np.diag(cm) / cm.sum(1))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class_accuracy": per_class.tolist(),
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }
