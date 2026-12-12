"""Particle swarm optimisation (PSO) clustering, after van der Merwe & Engelbrecht (2003).

Each particle is a full set of K cluster centres. The swarm minimises the mean squared
distance from every sample to its nearest centre (the k-means objective), with the
standard global-best update

    v <- w v + c1 r1 (personal_best - x) + c2 r2 (global_best - x)
    x <- x + v

By default one particle starts from the k-means solution and the swarm refines it (the
hybrid PSO of van der Merwe & Engelbrecht); the others start from random samples. Plain
PSO (kmeans_seed=False) often stalls in a poor local optimum on the real image
(test accuracy 57-97% depending on the random seed).
This replaces the MATLAB PSOt toolbox (Birge) used in the original project.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _cost(centres: np.ndarray, x: np.ndarray, x_sq: np.ndarray) -> float:
    d = x_sq[:, None] + (centres ** 2).sum(1)[None, :] - 2.0 * x @ centres.T
    return float(np.maximum(d.min(1), 0).mean())


@dataclass
class PSOClustering:
    n_clusters: int = 7
    n_particles: int = 30
    n_iter: int = 200
    w_start: float = 0.9     # inertia, decreased linearly to w_end
    w_end: float = 0.4
    c1: float = 1.49445      # cognitive (personal best) weight
    c2: float = 1.49445      # social (global best) weight
    v_max_frac: float = 0.2  # velocity clamp as a fraction of each feature's range
    seed: int = 0
    kmeans_seed: bool = True  # hybrid PSO: one particle starts from the k-means solution
    history_: list = field(default_factory=list)

    def fit(self, x: np.ndarray) -> "PSOClustering":
        rng = np.random.default_rng(self.seed)
        x = np.asarray(x, dtype=np.float64)
        x_sq = (x * x).sum(1)
        lo, hi = x.min(0), x.max(0)
        v_max = self.v_max_frac * (hi - lo)
        k, dim = self.n_clusters, x.shape[1]

        # every particle starts from K randomly chosen samples
        pos = np.stack([x[rng.choice(len(x), k, replace=False)] for _ in range(self.n_particles)])
        if self.kmeans_seed:
            from sklearn.cluster import KMeans
            pos[0] = KMeans(n_clusters=k, n_init=3, random_state=self.seed).fit(x).cluster_centers_
        vel = rng.uniform(-1, 1, size=pos.shape) * v_max * 0.1
        cost = np.array([_cost(p, x, x_sq) for p in pos])
        p_best, p_cost = pos.copy(), cost.copy()
        g = int(np.argmin(p_cost))
        g_best, g_cost = p_best[g].copy(), p_cost[g]
        self.history_ = [g_cost]

        for it in range(self.n_iter):
            w = self.w_start - (self.w_start - self.w_end) * it / max(1, self.n_iter - 1)
            r1 = rng.random(pos.shape)
            r2 = rng.random(pos.shape)
            vel = w * vel + self.c1 * r1 * (p_best - pos) + self.c2 * r2 * (g_best[None] - pos)
            vel = np.clip(vel, -v_max, v_max)
            pos = np.clip(pos + vel, lo, hi)
            cost = np.array([_cost(p, x, x_sq) for p in pos])
            better = cost < p_cost
            p_best[better], p_cost[better] = pos[better], cost[better]
            g = int(np.argmin(p_cost))
            if p_cost[g] < g_cost:
                g_best, g_cost = p_best[g].copy(), p_cost[g]
            self.history_.append(g_cost)

        self.cluster_centers_ = g_best
        self.cost_ = g_cost
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        d = (x * x).sum(1)[:, None] + (self.cluster_centers_ ** 2).sum(1)[None, :] \
            - 2.0 * x @ self.cluster_centers_.T
        return d.argmin(1)
