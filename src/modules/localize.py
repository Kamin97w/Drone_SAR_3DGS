"""M3: refine a fused peak into a continuous person position with Huber-IRLS.

Adapted from the multi-ray localisation of Bai & Zhu (2026) (huber_irls.py in Code.rar):
find the 3D point closest to a bundle of rays in the least-squares sense, down-weighting
rays with large perpendicular residual (Huber) and weighting each ray by
q = |r . n| / slant_range (steep, short rays are more reliable). The result is then
projected onto the ground plane ("Z decoupling": height is fixed by the plane).
Units are COLMAP units of the flight.
"""
from __future__ import annotations

import numpy as np

from .camera import rays_world
from .fusion import Flight
from .geometry import intersect_plane


def detection_rays(fl: Flight, stamps: list[str], uv: np.ndarray):
    """Per detection: camera centre, unit ray, ground point (3D), slant range, ground (a, b)."""
    C = np.zeros((len(uv), 3)); R = np.zeros((len(uv), 3))
    for s in set(stamps):
        idx = np.array([i for i, t in enumerate(stamps) if t == s])
        p = fl.poses[s]
        o, d = rays_world(fl.cam, p.R_c2w, p.C, uv[idx])
        C[idx], R[idx] = o, d
    G, ok = intersect_plane(C, R, fl.n, fl.d)
    slant = np.linalg.norm(G - C, axis=1)
    ab = np.stack([G @ fl.e1, G @ fl.e2], 1)
    return C, R, G, slant, ab, ok


def solve_point(C, r, w, init, delta=None, iters=10, tol=1e-6, gamma=1e-9):
    """Weighted LS point nearest to rays; Huber reweighting if delta is given."""
    I3 = np.eye(3)
    M = I3[None] - np.einsum("ni,nj->nij", r, r)
    MC = np.einsum("nij,nj->ni", M, C)
    P = init.copy()
    for _ in range(iters if delta else 1):
        if delta:
            diff = P - C
            perp = diff - (diff * r).sum(1, keepdims=True) * r
            d = np.linalg.norm(perp, axis=1)
            alpha = np.where(d <= delta, 1.0, delta / np.maximum(d, 1e-12))
        else:
            alpha = np.ones(len(C))
        ww = w * alpha
        A = np.einsum("n,nij->ij", ww, M) + gamma * I3
        b = np.einsum("n,ni->i", ww, MC)
        P_new = np.linalg.solve(A, b)
        done = np.linalg.norm(P_new - P) < tol
        P = P_new
        if done:
            break
    return P


def project_to_plane(fl: Flight, P: np.ndarray) -> np.ndarray:
    """3D point -> ground (a, b) after projecting onto the plane."""
    P = P - (P @ fl.n - fl.d) * fl.n
    return np.array([P @ fl.e1, P @ fl.e2])
