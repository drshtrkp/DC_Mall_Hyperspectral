"""Diffusion maps (Coifman & Lafon 2006; Nadler, Lafon, Coifman & Kevrekidis 2005).

The pixels are treated as nodes of a graph with Gaussian edge weights; a random walk
on that graph defines a Markov matrix P whose leading non-trivial eigenvectors,
scaled by their eigenvalues, give low-dimensional "diffusion coordinates".
New points (here: every pixel of the full image) are embedded with the Nystrom
extension, so the map is computed on a down-sampled set of pixels only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


@dataclass
class DiffusionMap:
    n_components: int = 3
    alpha: float = 1.0     # 0: classical graph Laplacian, 0.5: Fokker-Planck, 1: Laplace-Beltrami
    t: int = 1             # diffusion time
    epsilon: float | None = None  # kernel width; default = median squared distance

    def fit(self, x: np.ndarray) -> "DiffusionMap":
        x = np.asarray(x, dtype=np.float64)
        d2 = _sq_dists(x, x)
        if self.epsilon is None:
            self.epsilon = float(np.median(d2[np.triu_indices_from(d2, k=1)]))
        k = np.exp(-d2 / self.epsilon)
        q = k.sum(1)                                   # density estimate
        k_alpha = k / np.outer(q ** self.alpha, q ** self.alpha)
        d = k_alpha.sum(1)
        a = k_alpha / np.sqrt(np.outer(d, d))          # symmetric conjugate of P = D^-1 K
        vals, vecs = eigsh(a, k=self.n_components + 1, which="LA")
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        psi = vecs / np.sqrt(d)[:, None]               # right eigenvectors of P
        psi = psi / psi[:, [0]]                         # trivial eigenvector becomes all ones
        self.x_, self.q_, self.d_ = x, q, d
        self.eigenvalues_ = vals[1:]
        self.psi_ = psi[:, 1:]
        self.embedding_ = self.psi_ * self.eigenvalues_ ** self.t
        return self

    def transform(self, x_new: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Nystrom extension: psi_j(x) = (1/lambda_j) sum_y p(x, y) psi_j(y)."""
        out = np.empty((len(x_new), self.n_components))
        for s in range(0, len(x_new), chunk):
            xb = np.asarray(x_new[s:s + chunk], dtype=np.float64)
            k = np.exp(-_sq_dists(xb, self.x_) / self.epsilon)
            qb = k.sum(1)
            k_alpha = k / np.outer(qb ** self.alpha, self.q_ ** self.alpha)
            p = k_alpha / k_alpha.sum(1, keepdims=True)
            out[s:s + chunk] = (p @ self.psi_) / self.eigenvalues_ * self.eigenvalues_ ** self.t
        return out
