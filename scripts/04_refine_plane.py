"""Refine ground plane (normal + offset) per flight by tightening label clusters.

Usage: python scripts/04_refine_plane.py F0 F1 F2
"""
import importlib.util, sys, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modules.camera import PinholeCamera, rays_world
from modules.geometry import intersect_plane
from modules.io_poses import load_thermal_poses, THERMAL_FOV_DEG

LABELS = Path("data/YOLO/data/SARAOS/img/TEST"); RAW = Path("data/RAW_lowresRGB")


def load(flight):
    poses = load_thermal_poses(RAW / flight)
    cam = PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG)
    O, D, ids = [], [], []
    for i, p in enumerate(sorted((LABELS / flight).glob("orig_????????_??????.txt"))):
        k = p.stem[5:]
        a = np.loadtxt(p, ndmin=2) if p.stat().st_size else np.zeros((0, 5))
        if k not in poses or not a.size:
            continue
        o, d = rays_world(cam, poses[k].R_c2w, poses[k].C, a[:, 1:3] * 512)
        O.append(o); D.append(d); ids += [i] * len(o)
    return np.vstack(O), np.vstack(D), np.array(ids), poses


def normal(a, b):
    n = np.array([a, b, 1.0]); return n / np.linalg.norm(n)


def score(x, O, D, ids):
    n, d = normal(x[0], x[1]), x[2]
    P, ok = intersect_plane(O, D, n, d)
    P, i2 = P[ok], ids[ok]
    if len(P) < 50: return 1e3
    dist, idx = cKDTree(P).query(P, k=8)
    s = [dist[r][i2[idx[r]] != i2[r]][:1] for r in range(len(P))]
    s = np.concatenate([x for x in s if len(x)])
    return float(np.mean(np.minimum(s, 0.3)))   # robust mean of NN dist


for fl in sys.argv[1:]:
    O, D, ids, poses = load(fl)
    best = None
    for d in np.arange(4, 25, 0.5):               # coarse scan, flat start
        s = score([0, 0, d], O, D, ids)
        if best is None or s < best[0]: best = (s, d)
    x0 = np.array([0.0, 0.0, best[1]])
    r = minimize(score, x0, args=(O, D, ids), method="Nelder-Mead",
                 options=dict(xatol=1e-3, fatol=1e-5, initial_simplex=np.array(
                     [x0, x0 + [.1, 0, 0], x0 + [0, .1, 0], x0 + [0, 0, .5]])))
    n = normal(*r.x[:2]); d = r.x[2]
    h = np.median([d - n @ p.C for p in poses.values()])
    print(f"{fl}: flat-plane d={best[1]:.1f} score={best[0]:.4f} -> refined score={r.fun:.4f} "
          f"normal={n.round(3)} d={d:.2f} cam height={h:.2f}")
