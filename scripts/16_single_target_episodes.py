"""Huber-IRLS as THE aggregator, evaluated as "single-target episodes" (level B of the plan).

For every real person (cluster of label hits) the episode contains ALL detections (false positives included)
whose ground point lies within `gate` of that person; no M2 involved, so a bad gate/noise hurts directly.
Estimators per episode: best-single-frame, median of ground hits (the IRLS start), mean, L2 multi-ray,
Huber-IRLS (delta tuned on even frames) and Huber-IRLS with the plan's fixed delta (3 m ~ 0.9 units under the 35 m assumption).
Episodes with < 3 detections count as failures. Tune on even frames, report odd frames, F0-F6.
Usage: DET_JSON=... python scripts/16_single_target_episodes.py
"""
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

DELTAS = (0.05, 0.1, 0.3, 0.9); PAPER = 0.9
cache = {}
def prep(n, parity):
    if (n, parity) not in cache:
        fl, dets, uv, ab, gs, gab = X.load(n, parity)
        st = [d.timestamp for d in dets]; conf = np.array([d.conf for d in dets])
        C, Rr, G, slant, _, ok = detection_rays(fl, st, uv)
        cache[(n, parity)] = (fl, ab, conf, C, Rr, G, slant, gt_people(gab))
    return cache[(n, parity)]


def episodes(parity, gate, cmin, deltas):
    """errors per estimator; fails = episodes with fewer than 3 rays"""
    out = {k: [] for k in ["best", "median", "mean", "l2"] + [f"h{d}" for d in deltas]}; fails = 0; total = 0
    for n in X.FLIGHTS:
        fl, ab, conf, C, Rr, G, slant, people = prep(n, parity)
        for gt in people:
            total += 1
            mem = np.flatnonzero((np.linalg.norm(ab - gt, axis=1) < gate) & (conf >= cmin))
            if len(mem) < 3: fails += 1; continue
            q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9)
            init = np.median(G[mem], axis=0)
            out["best"].append(np.linalg.norm(ab[mem[np.argmax(conf[mem])]] - gt))
            out["median"].append(np.linalg.norm(project_to_plane(fl, init) - gt))
            out["mean"].append(np.linalg.norm(ab[mem].mean(0) - gt))
            out["l2"].append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], np.ones(len(mem)), init)) - gt))
            for d in deltas:
                out[f"h{d}"].append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], q, init, delta=d)) - gt))
    return {k: np.array(v) for k, v in out.items()}, fails, total


print(f"Detections: {os.environ['DET_JSON']}\nposition error (COLMAP units; x~3.3 = metres under the 35 m assumption); held-out odd frames")
for cmin in (0.0001, 0.05):
    for gate in (0.5, 1.0, 2.0):
        ev, _, _ = episodes(0, gate, cmin, DELTAS)
        bd = min(DELTAS, key=lambda d: np.median(ev[f"h{d}"]) if len(ev[f"h{d}"]) else 9)
        e, fails, total = episodes(1, gate, cmin, DELTAS)
        print(f"\nconf >= {cmin}, gate {gate}: episodes {total - fails}/{total} (fewer than 3 rays: {fails}); delta tuned on even = {bd}")
        print(f"  {'estimator':26s}{'median':>8s}{'p90':>8s}{'max':>8s}")
        for k, name in (("best", "best single frame"), ("median", "median of ground hits"), ("mean", "mean of ground hits"),
                        ("l2", "L2 multi-ray"), (f"h{bd}", f"Huber-IRLS (delta {bd})"), (f"h{PAPER}", f"Huber-IRLS (plan: delta {PAPER})")):
            v = e[k]
            if len(v): print(f"  {name:26s}{np.median(v):8.3f}{np.percentile(v, 90):8.3f}{v.max():8.3f}")
