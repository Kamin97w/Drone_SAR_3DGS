"""M1: fuse per-image detections on the ground plane (no Bayes yet).

Units are the flight's COLMAP units (see outputs/ground_plane.json); multiply
by metres_per_unit only for reporting.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter, maximum_filter

from .camera import PinholeCamera, rays_world
from .geometry import intersect_plane
from .io_poses import THERMAL_FOV_DEG, load_thermal_poses

PLANES = Path("outputs/ground_plane.json")
LABELS = Path("data/YOLO/data/SARAOS/img/TEST")
RAW = Path("data/RAW_lowresRGB")


@dataclass
class Flight:
    name: str
    poses: dict
    n: np.ndarray
    d: float
    e1: np.ndarray
    e2: np.ndarray
    cam: PinholeCamera

    @classmethod
    def load(cls, name: str, plane_file: Path = PLANES) -> "Flight":
        p = json.load(open(plane_file))["flights"][name]
        n = np.array(p["n"], float); n /= np.linalg.norm(n)
        e1 = np.cross(n, [0, 1, 0.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        return cls(name, load_thermal_poses(RAW / name), n, p["d"], e1, e2,
                   PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG))

    def to_ground(self, stamps: list[str], uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels -> 2D ground coordinates (a, b) in plane basis, and validity mask."""
        pts = np.full((len(uv), 3), np.nan)
        for s in set(stamps):
            idx = np.array([i for i, t in enumerate(stamps) if t == s])
            p = self.poses[s]
            o, dr = rays_world(self.cam, p.R_c2w, p.C, uv[idx])
            pts[idx], _ = intersect_plane(o, dr, self.n, self.d)
        ok = ~np.isnan(pts).any(1)
        ab = np.stack([pts @ self.e1, pts @ self.e2], 1)
        return ab, ok


def gt_labels(fl: Flight) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Ground-truth label centres: (stamps, pixel uv (N,2), ground ab (N,2))."""
    stamps, uv = [], []
    for p in sorted((LABELS / fl.name).glob("orig_????????_??????.txt")):
        k = p.stem[5:]
        if k not in fl.poses or p.stat().st_size == 0:
            continue
        a = np.loadtxt(p, ndmin=2)
        for r in a:
            stamps.append(k); uv.append(r[1:3] * 512)
    uv = np.array(uv)
    ab, ok = fl.to_ground(stamps, uv)
    return [s for s, o in zip(stamps, ok) if o], uv[ok], ab[ok]


def gt_people(ab: np.ndarray, link: float = 0.3, min_views: int = 2) -> np.ndarray:
    """Cluster GT label hits across images into persons; keep those seen >= min_views."""
    lab = fcluster(linkage(ab, "single"), link, "distance")
    cs = []
    for c in np.unique(lab):
        m = lab == c
        if m.sum() >= min_views:
            cs.append(ab[m].mean(0))
    return np.array(cs)


def fuse_grid(ab: np.ndarray, w: np.ndarray, cell: float = 0.1, sigma_cells: float = 3.0,
              min_score: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Confidence-weighted accumulation on a ground grid; returns peaks (ab) and scores."""
    lo, hi = ab.min(0) - 1, ab.max(0) + 1
    shape = np.ceil((hi - lo) / cell).astype(int)
    H = np.zeros(shape)
    ij = ((ab - lo) / cell).astype(int)
    np.add.at(H, (ij[:, 0], ij[:, 1]), w)
    S = gaussian_filter(H, sigma_cells)
    pk = (S == maximum_filter(S, size=int(4 * sigma_cells) | 1)) & (S > min_score)
    ii = np.argwhere(pk)
    return lo + (ii + 0.5) * cell, S[pk]


def match_ap(pred: np.ndarray, score: np.ndarray, gt: np.ndarray, radius: float):
    """Greedy matching by score; returns (precision, recall, ap) arrays/value."""
    order = np.argsort(-score)
    used = np.zeros(len(gt), bool); tp = np.zeros(len(pred))
    for r, i in enumerate(order):
        if len(gt) == 0: break
        dd = np.linalg.norm(gt - pred[i], axis=1); dd[used] = np.inf
        j = dd.argmin()
        if dd[j] <= radius:
            used[j] = True; tp[r] = 1
    ctp = np.cumsum(tp); prec = ctp / np.arange(1, len(pred) + 1); rec = ctp / max(len(gt), 1)
    ap = np.sum(np.diff(np.r_[0, rec]) * prec)
    return prec, rec, float(ap)


def frame_index(flight: str) -> dict[str, int]:
    """Index of each stamp in the sorted label files (same order as calibrate.label_rays)."""
    return {p.stem[5:]: i for i, p in
            enumerate(sorted((LABELS / flight).glob("orig_????????_??????.txt")))}
