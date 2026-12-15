"""Ray / ground-plane geometry.

A plane is given as (n, d) with unit normal n and offset d: points X on the
plane satisfy n . X = d. The ground plane is expressed in the same world frame
as the poses (COLMAP frame of the flight, see io_poses).
"""
from __future__ import annotations

import numpy as np

from .camera import PinholeCamera, rays_world


def intersect_plane(
    origins: np.ndarray, dirs: np.ndarray, n: np.ndarray, d: float, eps: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect rays with the plane n . X = d.

    Returns (points (N, 3), valid (N,) bool). A ray is valid when it is not
    parallel to the plane and the hit lies in front of the origin (t > 0).
    Invalid rows of `points` are NaN.
    """
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    denom = dirs @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (d - origins @ n) / denom
    valid = (np.abs(denom) > eps) & (t > 0)
    with np.errstate(invalid="ignore"):
        pts = np.where(valid[:, None], origins + t[:, None] * dirs, np.nan)
    return pts, valid


def pixels_to_ground(
    cam: PinholeCamera, R_c2w: np.ndarray, C: np.ndarray, uv: np.ndarray,
    n: np.ndarray, d: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) -> ground points (N, 3) and validity mask."""
    o, dirs = rays_world(cam, R_c2w, C, uv)
    return intersect_plane(o, dirs, n, d)


def _svd_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    return n, float(n @ c)


def fit_plane(
    points: np.ndarray, thresh: float, n_trials: int = 500, seed: int = 0
) -> tuple[np.ndarray, float]:
    """RANSAC plane through points (N, 3); returns (n, d) with n . X = d.

    `thresh` is the inlier distance in the units of `points`. Plain least
    squares is not used: a few far outliers (e.g. canopy points) dominate the
    variance and flip the plane normal.
    """
    P = np.asarray(points, dtype=float)
    rng = np.random.default_rng(seed)
    best_n, best_d, best_count = None, 0.0, -1
    for _ in range(n_trials):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        d = float(n @ a)
        count = int((np.abs(P @ n - d) < thresh).sum())
        if count > best_count:
            best_n, best_d, best_count = n, d, count
    if best_n is None:
        raise ValueError("Could not fit a plane: points are degenerate")
    inl = np.abs(P @ best_n - best_d) < thresh
    return _svd_plane(P[inl])
