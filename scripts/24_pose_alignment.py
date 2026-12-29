"""Own version of 'pose-based alignment' figure: overlay two consecutive thermal frames (previous = red, current = green),
without alignment and after warping the previous frame into the current one with the camera poses + fitted ground plane.
People (on the ground) should turn yellow (overlap) after alignment. Usage: python scripts/24_pose_alignment.py [F0 F6 ...] -> outputs/align/<F>.png"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import map_coordinates
from modules.fusion import Flight
from modules.camera import rays_world
from modules.geometry import intersect_plane
LAB = Path("data/YOLO/data/SARAOS/img/TEST"); os.makedirs("outputs/align", exist_ok=True)

def norm(a):
    lo, hi = np.percentile(a, (1, 99.7)); return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)

def warp(fl, t_prev, t_cur, img_prev):
    uu, vv = np.meshgrid(np.arange(512) + 0.0, np.arange(512) + 0.0)
    uv = np.stack([uu.ravel(), vv.ravel()], 1); pc = fl.poses[t_cur]; pp = fl.poses[t_prev]
    o, d = rays_world(fl.cam, pc.R_c2w, pc.C, uv)
    G, ok = intersect_plane(o, d, fl.n, fl.d)
    Xc = (G - pp.C) @ pp.R_c2w; up = fl.cam.project(Xc)
    out = map_coordinates(img_prev, [up[:, 1].reshape(512, 512), up[:, 0].reshape(512, 512)], order=1, cval=0)
    return out

def run(name):
    fl = Flight.load(name, Path("outputs/ground_plane_even.json"))
    ts = sorted(t for t in fl.poses if (LAB / name / f"orig_{t}.png").exists())
    cand = []
    for a, b in zip(ts[:-1], ts[1:]):
        f = LAB / name / f"orig_{b}.txt"
        n = 0 if not f.exists() or f.stat().st_size == 0 else len(np.loadtxt(f, ndmin=2))
        sh = np.linalg.norm(fl.poses[a].C - fl.poses[b].C)
        if n >= 2 and sh > 0.3: cand.append((n, a, b))
    n, a, b = sorted(cand)[-1] if cand else (0, ts[10], ts[11])
    ia = np.asarray(Image.open(LAB / name / f"orig_{a}.png").convert("L"), float); ib = np.asarray(Image.open(LAB / name / f"orig_{b}.png").convert("L"), float)
    wa = warp(fl, a, b, ia)
    rgb = lambda p, c: np.dstack([norm(p), norm(c), np.zeros_like(c)])
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
    for x, im, t in zip(ax, [norm(ia), norm(ib), rgb(ia, ib), rgb(wa, ib)],
                        [f"{name} previous {a}", f"current {b}", "overlay WITHOUT alignment", "overlay WITH pose + ground-plane alignment"]):
        x.imshow(im, cmap="gray" if im.ndim == 2 else None); x.set_title(t, fontsize=10); x.axis("off")
    fig.tight_layout(); fig.savefig(f"outputs/align/{name}.png", dpi=80); plt.close(fig)
    print(name, a, b, "labels", n)

for n in (sys.argv[1:] or ["F0", "F2", "F6"]): run(n)
