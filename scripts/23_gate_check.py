"""Huber position error per flight vs gate size, with min distance between neighbouring persons (crowding)."""
import importlib.util, os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
os.environ.setdefault("DET_JSON", "outputs/yolox/yolox_test_noAHE.json")
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("extra13", ROOT / "scripts" / "13_extra_experiments.py")
X = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(X)
from modules.fusion import gt_people
from modules.localize import detection_rays, project_to_plane, solve_point
print("flight | median nearest-neighbour person distance | Huber(q*conf) median error [units] at gate 0.15 / 0.3 / 0.5 / 1.0")
for n in X.FLIGHTS:
    fl, dets, uv, ab, gs, gab = X.load(n, 1)
    st = [d.timestamp for d in dets]; conf = np.array([d.conf for d in dets])
    C, Rr, G, slant, _, ok = detection_rays(fl, st, uv); P = gt_people(gab)
    D = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(D, 9)
    row = []
    for gate in (0.15, 0.3, 0.5, 1.0):
        er = []
        for gt in P:
            mem = np.flatnonzero((np.linalg.norm(ab - gt, axis=1) < gate) & (conf >= 0.05))
            if len(mem) < 3: continue
            q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9)
            er.append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], q * conf[mem], np.median(G[mem], axis=0), delta=0.9)) - gt))
        row.append(f"{np.median(er):.3f}({len(er)}/{len(P)})")
    print(f"{n} | {np.median(D.min(1)):.2f} (min {D.min():.2f}) | " + " / ".join(row))
