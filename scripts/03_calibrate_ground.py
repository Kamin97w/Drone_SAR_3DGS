"""Find the ground plane offset (in COLMAP units) of one flight from GT labels.

Idea: a person is one physical spot. Rays through the same person from many
images meet on the ground, so the right plane makes label hits from different
images cluster tightly. Scan the offset d along the plane normal and keep the
d with the tightest clustering.

Usage: python scripts/03_calibrate_ground.py F0
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modules.camera import PinholeCamera                        # noqa: E402
from modules.geometry import fit_plane, intersect_plane        # noqa: E402
from modules.camera import rays_world                           # noqa: E402
from modules.io_poses import load_thermal_poses, THERMAL_FOV_DEG  # noqa: E402

LABELS = Path("data/YOLO/data/SARAOS/img/TEST")
RAW = Path("data/RAW_lowresRGB")


def load_labels(flight):
    out = {}
    for p in sorted((LABELS / flight).glob("orig_????????_??????.txt")):
        a = np.loadtxt(p, ndmin=2)
        if a.size:
            out[p.stem[5:]] = a[:, 1:3] * 512
    return out


def main(flight):
    poses = load_thermal_poses(RAW / flight)
    labels = {k: v for k, v in load_labels(flight).items() if k in poses}
    print(flight, "labelled images:", len(labels), "boxes:", sum(len(v) for v in labels.values()))
    cam = PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG)
    ray = {}
    for k, uv in labels.items():
        p = poses[k]
        ray[k] = rays_world(cam, p.R_c2w, p.C, uv)
    # plane normal from sparse COLMAP points (canopy), robust
    pts = np.array([[float(a) for a in l.split()[1:4]] for l in
                    open(RAW / flight / "poses/COLMAP/points3D.txt") if not l.startswith("#")])
    sel = pts[(pts[:, 2] > 0) & (pts[:, 2] < 20)]
    n, d0 = fit_plane(sel, thresh=0.3)
    n = n if n[2] > 0 else -n
    d0 = float(n @ np.median(sel, 0)) if False else d0 * (1 if n[2] > 0 else 1)
    print("normal", n.round(3), "canopy offset", round(d0, 2))
    ids = np.concatenate([[i] * len(v) for i, v in enumerate(labels.values())])
    O = np.vstack([ray[k][0] for k in labels]); D = np.vstack([ray[k][1] for k in labels])
    best = []
    for d in np.arange(d0 - 3, d0 + 25, 0.25):
        P, ok = intersect_plane(O, D, n, d)
        P, i2 = P[ok], ids[ok]
        if len(P) < 50:
            continue
        tree = cKDTree(P)
        dist, idx = tree.query(P, k=8)
        # nearest neighbour from a different image
        s = []
        for r in range(len(P)):
            m = i2[idx[r]] != i2[r]
            if m.any():
                s.append(dist[r][m][0])
        s = np.array(s)
        best.append((d, np.median(s), len(s) / len(P)))
    best = np.array(best)
    for d, m, f in best[::4]:
        print(f"d={d:6.2f}  median NN dist={m:7.3f}  frac={f:.2f}")
    i = best[:, 1].argmin()
    print("BEST d =", best[i, 0], "median NN =", best[i, 1], "| camera height above plane (median):",
          np.median([d0 * 0 + best[i, 0] - n @ poses[k].C for k in labels]))


main(sys.argv[1])
