"""Try to georegister the COLMAP camera trajectory of each flight onto its KML GPS track (similarity: scale, rotation about
vertical, translation, optional mirror) by chamfer matching in the ground plane. GPS has no timestamps, so shapes are matched.
Usage: python scripts/20_georegister.py [F1 F2 ...]
"""
import json, re, sys, warnings
from pathlib import Path
import numpy as np
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from modules.fusion import Flight

kml = Path("data/RAW_lowresRGB/_flights/SARAOS.kml").read_text(encoding="utf-8"); tr = {}
for d in re.split(r"<Document>", kml)[1:]:
    n = re.search(r"<name>([^<]*)</name>", d).group(1).split()[0]
    co = re.search(r"<coordinates>([^<]*)</coordinates>", d, re.S).group(1).split()
    tr[n] = np.array([[float(x) for x in c.split(",")] for c in co])
T = Transformer.from_crs(4326, 31255, always_xy=True)


def densify(P, step=0.5):
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(int(np.linalg.norm(b - a) / step), 1); out += [a + (b - a) * j / k for j in range(1, k + 1)]
    return np.array(out)


def rot(t): return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def cost(p, cam, tree, mirror, trim=0.85):
    """two-way trimmed chamfer: camera track -> GPS and GPS -> camera track (stops the track collapsing to a point)"""
    s, th, tx, ty = p
    if not 2.5 <= s <= 6.0: return 1e3
    X = cam * np.array([1, -1 if mirror else 1]); Y = s * X @ rot(th).T + [tx, ty]
    d1 = np.sort(tree[0].query(Y)[0]); d2 = np.sort(cKDTree(Y).query(tree[1])[0])
    return 0.5 * (d1[:int(trim * len(d1))].mean() + d2[:int(trim * len(d2))].mean())


res = {}
for f in (sys.argv[1:] or [f"F{i}" for i in range(1, 7)]):
    fl = Flight.load(f, Path("outputs/ground_plane.json"))
    C = np.array([p.C for _, p in sorted(fl.poses.items())]); cam = np.stack([C @ fl.e1, C @ fl.e2], 1)
    g = tr[f]; a70 = np.percentile(g[:, 2], 70); sv = g[np.abs(g[:, 2] - a70) < 8]; x, y = T.transform(sv[:, 0], sv[:, 1]); gps = densify(np.stack([x, y], 1))
    tree = (cKDTree(gps), gps); cc = cam - cam.mean(0); gm = gps.mean(0); coarse = []
    for mirror in (False, True):                       # coarse grid, translation = centroid match
        for s_ in np.arange(2.5, 5.51, 0.25):
            for th in np.radians(np.arange(0, 360, 4)):
                p0 = np.array([s_, th, *gm]); coarse.append((cost(p0, cc, tree, mirror), p0, mirror))
    coarse.sort(key=lambda b: b[0]); best = []
    for _, p0, mirror in coarse[:40]:                  # refine the 40 best starts
        r = minimize(cost, p0, args=(cc, tree, mirror), method="Nelder-Mead", options=dict(xatol=1e-2, fatol=1e-3, maxiter=400))
        best.append((r.fun, r.x, mirror))
    best.sort(key=lambda b: b[0]); b0 = best[0]
    # best cost among solutions with a clearly different rotation or scale (uniqueness check)
    other = next((b for b in best[1:] if abs(((b[1][1] - b0[1][1] + np.pi) % (2 * np.pi)) - np.pi) > 0.5 or abs(b[1][0] - b0[1][0]) > 0.5 or b[2] != b0[2]), None)
    print(f"{f}: best scale {b0[1][0]:.2f} m/unit, rot {np.degrees(b0[1][1]) % 360:.0f} deg, mirror {b0[2]}, trimmed mean distance {b0[0]:.2f} m | "
          f"best different solution: {other[0]:.2f} m (scale {other[1][0]:.2f}) | GPS survey pts {len(sv)}, cams {len(cam)}", flush=True)
    res[f] = dict(scale=float(b0[1][0]), rot=float(b0[1][1]), t=[float(b0[1][2]), float(b0[1][3])], mirror=bool(b0[2]), cost=float(b0[0]),
                  cost_other=float(other[0]) if other else None)
json.dump(res, open("outputs/georegister.json", "w"), indent=1)
