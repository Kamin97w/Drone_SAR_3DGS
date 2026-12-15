"""Ground-plane calibration from GT label rays (see scripts/07_calibrate_all.py).

A person is one physical spot, so label rays from different images meet on the
ground. We search plane (normal, offset) that makes label hits from different
images cluster tightest (robust mean nearest-neighbour distance across images).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .camera import PinholeCamera, rays_world
from .geometry import intersect_plane
from .io_poses import THERMAL_FOV_DEG, load_thermal_poses

LABELS = Path("data/YOLO/data/SARAOS/img/TEST")
RAW = Path("data/RAW_lowresRGB")


def label_rays(flight: str, keep=lambda stamp, idx: True):
    poses = load_thermal_poses(RAW / flight)
    cam = PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG)
    O, D, ids = [], [], []
    files = sorted((LABELS / flight).glob("orig_????????_??????.txt"))
    for i, p in enumerate(files):
        k = p.stem[5:]
        if k not in poses or p.stat().st_size == 0 or not keep(k, i):
            continue
        a = np.loadtxt(p, ndmin=2)
        o, d = rays_world(cam, poses[k].R_c2w, poses[k].C, a[:, 1:3] * 512)
        O.append(o); D.append(d); ids += [i] * len(o)
    return np.vstack(O), np.vstack(D), np.array(ids), poses


def _normal(a, b):
    n = np.array([a, b, 1.0]); return n / np.linalg.norm(n)


def _score(x, O, D, ids):
    n, d = _normal(x[0], x[1]), x[2]
    P, ok = intersect_plane(O, D, n, d)
    P, i2 = P[ok], ids[ok]
    if len(P) < 50:
        return 1.0
    dist, idx = cKDTree(P).query(P, k=8)
    other = i2[idx] != i2[:, None]
    first = np.where(other.any(1), dist[np.arange(len(P)), other.argmax(1)], np.nan)
    first = first[~np.isnan(first)]
    return float(np.mean(np.minimum(first, 0.3))) if len(first) else 1.0


def calibrate(flight: str, keep=lambda stamp, idx: True):
    """Returns dict(n, d, score, cam_height_units, n_labels)."""
    O, D, ids, poses = label_rays(flight, keep)
    scan = [(_score([0, 0, d], O, D, ids), d) for d in np.arange(2, 40, 0.5)]
    d0 = min(scan)[1]
    x0 = np.array([0.0, 0.0, d0])
    r = minimize(_score, x0, args=(O, D, ids), method="Nelder-Mead", options=dict(
        xatol=1e-3, fatol=1e-6,
        initial_simplex=np.array([x0, x0 + [.1, 0, 0], x0 + [0, .1, 0], x0 + [0, 0, .5]])))
    n, d = _normal(*r.x[:2]), float(r.x[2])
    h = float(np.median([d - n @ p.C for p in poses.values()]))
    return dict(n=[round(float(v), 4) for v in n], d=round(d, 3), score=round(float(r.fun), 5),
                cam_height_units=round(h, 3), n_labels=int(len(O)))
