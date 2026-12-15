"""M2: Bayesian grid filter on the ground plane (log-odds per cell).

For every image, each ground cell that the camera can see is updated:
  - a detection within `rho` pixels of the cell's projection adds w(conf),
    where w is the log-likelihood ratio learned from labelled frames
    (see LLRModel);
  - no detection adds the miss penalty -beta.
Cells outside the image are untouched, so unseen cells are not penalised.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from .fusion import Flight


@dataclass
class LLRModel:
    """w(conf) = logit(precision(conf bin)) - logit(overall precision)."""
    edges: np.ndarray
    w: np.ndarray

    @classmethod
    def fit(cls, conf: np.ndarray, tp: np.ndarray,
            edges=(0, .003, .01, .03, .1, .3, .6, 1.01), min_count: int = 30) -> "LLRModel":
        edges = np.array(edges, float)
        b = np.clip(np.digitize(conf, edges) - 1, 0, len(edges) - 2)
        logit = lambda p: np.log(p / (1 - p))
        p_all = np.clip(tp.mean(), 1e-4, 1 - 1e-4)
        w = np.zeros(len(edges) - 1)
        for i in range(len(w)):
            m = b == i
            k, n = tp[m].sum(), m.sum()
            if n < min_count:      # too few samples: no evidence either way
                continue
            p = np.clip((k + 0.5) / (n + 1.0), 1e-4, 1 - 1e-4)   # Laplace-smoothed
            w[i] = logit(p) - logit(p_all)
        return cls(edges, w)

    def __call__(self, conf: np.ndarray) -> np.ndarray:
        b = np.clip(np.digitize(conf, self.edges) - 1, 0, len(self.w) - 1)
        return self.w[b]


class GridFilter:
    def __init__(self, fl: Flight, extent: tuple[np.ndarray, np.ndarray], cell: float = 0.15,
                 rho: float = 10.0, beta: float = 0.05, llr: LLRModel | None = None):
        self.fl, self.cell, self.rho, self.beta, self.llr = fl, cell, rho, beta, llr
        self.lo = np.asarray(extent[0], float)
        shape = np.ceil((np.asarray(extent[1]) - self.lo) / cell).astype(int)
        self.L = np.zeros(shape)
        self.N = np.zeros(shape)          # number of images that saw each cell
        a = self.lo[0] + (np.arange(shape[0]) + .5) * cell
        b = self.lo[1] + (np.arange(shape[1]) + .5) * cell
        A, B = np.meshgrid(a, b, indexing="ij")
        self.ab = np.stack([A.ravel(), B.ravel()], 1)
        self.X = (self.ab[:, :1] * fl.e1 + self.ab[:, 1:] * fl.e2 + fl.n * fl.d)  # 3D cell centres

    def update(self, stamp: str, uv: np.ndarray, conf: np.ndarray) -> None:
        p = self.fl.poses[stamp]
        Xc = (self.X - p.C) @ p.R_c2w                      # = R_c2w.T (X - C)
        vis = Xc[:, 2] > 0.1
        cam = self.fl.cam
        u = cam.fx * Xc[:, 0] / np.where(vis, Xc[:, 2], 1) + cam.cx
        v = cam.fy * Xc[:, 1] / np.where(vis, Xc[:, 2], 1) + cam.cy
        vis &= (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        idx = np.flatnonzero(vis)
        delta = np.full(len(idx), -self.beta)
        if len(uv):
            tree = cKDTree(uv)
            # best (largest) w among detections within rho of each visible cell
            cells = np.stack([u[idx], v[idx]], 1)
            near = tree.query_ball_point(cells, self.rho)
            w = self.llr(conf)
            for k, nb in enumerate(near):
                if nb:
                    delta[k] = w[nb].max()
        self.L.ravel()[idx] += delta
        self.N.ravel()[idx] += 1

    def score(self, norm: str = "raw") -> np.ndarray:
        """Per-cell score. raw = summed log-odds (grows with the number of views);
        mean = L / N; sqrt = L / sqrt(N) (a z-score-like statistic, comparable across flights)."""
        if norm == "raw":
            return self.L
        N = np.maximum(self.N, 1.0)
        return self.L / (N if norm == "mean" else np.sqrt(N))

    def peaks(self, min_score: float, size_cells: int = 7, norm: str = "raw") -> tuple[np.ndarray, np.ndarray]:
        S = self.score(norm)
        pk = (S == maximum_filter(S, size=size_cells)) & (S > min_score) & (self.N > 0)
        ii = np.argwhere(pk)
        return self.lo + (ii + .5) * self.cell, S[pk]
