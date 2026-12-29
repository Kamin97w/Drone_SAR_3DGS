"""Back-projection check: 3D person positions (Huber-IRLS, weights q*conf) projected into the thermal frames.

For each real person (cluster of label hits, as in script 16/17) take the detections on held-out odd frames within `gate`
of it (oracle gating), solve Huber-IRLS (delta 0.9), project the 3D point back into frames and draw it over the GT boxes.
Also prints the pixel distance between the projection and the GT box centre.
Usage: python scripts/21_backproject.py [F0 F2 ...]   -> outputs/backproj/<F>.png
"""
import importlib.util, os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
os.environ.setdefault("DET_JSON", "outputs/yolox/yolox_test_noAHE.json")
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("extra13", ROOT / "scripts" / "13_extra_experiments.py")
ARGS = sys.argv[1:]
X = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(X)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mp
from PIL import Image
from modules.fusion import gt_people
from modules.localize import detection_rays, project_to_plane, solve_point
GATE, DELTA, CMIN = 0.5, 0.9, 0.05  # gate must stay below the spacing of neighbouring persons (~0.9 units in F3/F4/F6)
LAB = Path("data/YOLO/data/SARAOS/img/TEST")

def run(name):
    fl, dets, uv, ab, gs, gab = X.load(name, 1)
    st = [d.timestamp for d in dets]; conf = np.array([d.conf for d in dets])
    C, Rr, G, slant, _, ok = detection_rays(fl, st, uv)
    pts = []
    for gt in gt_people(gab):
        mem = np.flatnonzero((np.linalg.norm(ab - gt, axis=1) < GATE) & (conf >= CMIN))
        if len(mem) < 3: continue
        q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9)
        pts.append(project_to_plane(fl, solve_point(C[mem], Rr[mem], q * conf[mem], np.median(G[mem], axis=0), delta=DELTA)))
    ab3 = np.array(pts); pts = ab3[:, :1] * fl.e1 + ab3[:, 1:2] * fl.e2 + fl.d * fl.n   # (a,b) -> 3D point on the plane
    def proj(t):
        p = fl.poses[t]; Xc = (pts - p.C) @ p.R_c2w          # = R_c2w^T (P - C)
        uvp = fl.cam.project(Xc); vis = (Xc[:, 2] > 0) & (uvp >= 0).all(1) & (uvp < 512).all(1)
        return uvp, vis
    def boxes(t):
        f = LAB / name / f"orig_{t}.txt"
        if not f.exists() or f.stat().st_size == 0: return np.zeros((0, 5))
        return np.loadtxt(f, ndmin=2)
    frames = sorted(set(gs)); errs = []
    for t in frames:
        b = boxes(t); uvp, vis = proj(t)
        for u, v in uvp[vis]:
            if len(b): errs.append(np.min(np.hypot(b[:, 1] * 512 - u, b[:, 2] * 512 - v)))
    pick = sorted(frames, key=lambda t: -len(boxes(t)))[:200]; pick = pick[:: max(1, len(pick) // 4)][:4]
    fig, ax = plt.subplots(2, 2, figsize=(12, 12))
    for a, t in zip(ax.ravel(), pick):
        a.imshow(np.asarray(Image.open(LAB / name / f"orig_{t}.png").convert("L")), cmap="inferno"); a.axis("off")
        b = boxes(t)
        for r in b:
            a.add_patch(mp.Rectangle(((r[1] - r[3] / 2) * 512, (r[2] - r[4] / 2) * 512), r[3] * 512, r[4] * 512, fill=False, ec="cyan", lw=1.5))
        uvp, vis = proj(t)
        for i, (u, v) in enumerate(uvp):
            if vis[i]:
                a.add_patch(plt.Circle((u, v), 10, fill=False, ec="lime", lw=2)); a.text(u + 10, v - 10, f"#{i+1}", color="lime", fontsize=10)
        a.set_title(f"{name} | {t} (GT={len(b)})")
    fig.tight_layout(); fig.savefig(f"outputs/backproj/{name}.png", dpi=90); plt.close(fig)
    e = np.array(errs)
    print(f"{name}: persons {len(pts)}, projections checked {len(e)}, pixel dist to nearest GT box centre: median {np.median(e):.1f}, p90 {np.percentile(e, 90):.1f}, <=10px {np.mean(e <= 10):.2f}")

for n in (ARGS) or X.FLIGHTS:
    run(n)
