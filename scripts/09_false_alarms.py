"""False alarms on person-free scenes F9 and F11 (no labels, so no calibrated ground plane).

The threshold is fixed on F0-F6 (odd frames) at the pooled-F1-optimal point, then counted on
F9/F11 for several assumed camera heights above ground (units: COLMAP). Plane normal = (0,0,1).
Usage: python scripts/09_false_alarms.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("m2", "scripts/08_eval_m2.py")
src = open("scripts/08_eval_m2.py").read().split("# 1) LLR model")[0]   # reuse helpers only
ns = {"__name__": "m2helpers", "__file__": str(Path("scripts/08_eval_m2.py").resolve())}; exec(compile(src, "m2helpers", "exec"), ns)
load, tp_flags, FLIGHTS, R = ns["load"], ns["tp_flags"], ns["FLIGHTS"], ns["R"]
from modules.bayes_filter import GridFilter, LLRModel
from modules.camera import PinholeCamera
from modules.fusion import Flight, fuse_grid, gt_people, match_ap
from modules.io_detections import load_detections
from modules.io_poses import THERMAL_FOV_DEG, load_thermal_poses

DET = ns["DET"]
conf_all, tp_all = [], []
for n in FLIGHTS:
    fl, dets, uv, ab, gs, gab = load(n, 0)
    tp, c = tp_flags(dets, ab, gs, gab); conf_all.append(c); tp_all.append(tp)
llr = LLRModel.fit(np.concatenate(conf_all), np.concatenate(tp_all))
BETA, RHO = 0.0, 8

def scored_peaks(fl, dets, uv, ab, people):
    lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5 if len(people) else np.percentile(ab, .5, 0) - .5
    hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5 if len(people) else np.percentile(ab, 99.5, 0) + .5
    gf = GridFilter(fl, (lo, hi), rho=RHO, beta=BETA, llr=llr)
    by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    return gf.peaks(-1e9)

# pooled F1-optimal thresholds on labelled flights, odd frames
rows = {"m1": [], "m2": []}; n_gt = 0
for n in FLIGHTS:
    fl, dets, uv, ab, gs, gab = load(n, 1)
    people = gt_people(gab); n_gt += len(people); conf = np.array([d.conf for d in dets])
    for key, (pk, sc) in {"m1": fuse_grid(ab, conf), "m2": scored_peaks(fl, dets, uv, ab, people)}.items():
        used = np.zeros(len(people), bool)
        for i in np.argsort(-sc):
            dd = np.linalg.norm(people - pk[i], axis=1); dd[used] = np.inf; j = dd.argmin()
            hit = dd[j] <= R
            if hit: used[j] = True
            rows[key].append((sc[i], hit))
thr = {}
for key, r in rows.items():
    r = sorted(r, key=lambda x: -x[0]); s = np.array([x[0] for x in r]); h = np.array([x[1] for x in r], float)
    tp = np.cumsum(h); prec = tp / np.arange(1, len(h) + 1); rec = tp / n_gt
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); k = f1.argmax()
    thr[key] = s[k]; print(f"{key}: F1-opt threshold={s[k]:.2f}  precision={prec[k]:.2f} recall={rec[k]:.2f}  (F0-F6 odd, {n_gt} persons)")

print("\nFalse alarms (peaks above threshold; true persons = 0)")
for name in ["F9", "F11"]:
    poses = load_thermal_poses(f"data/RAW_lowresRGB/{name}")
    dets = [d for d in load_detections(DET, flights={name}) if d.timestamp in poses]
    uv = np.array([[d.u, d.v] for d in dets]); conf = np.array([d.conf for d in dets])
    n = np.array([0, 0, 1.0]); e1 = np.cross(n, [0, 1, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    zc = np.median([p.C[2] for p in poses.values()]); cam = PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG)
    frames = len({d.timestamp for d in dets})
    for h in (8, 10, 12):
        fl = Flight(name, poses, n, zc + h, e1, e2, cam)
        ab, ok = fl.to_ground([d.timestamp for d in dets], uv)
        dd = [d for d, o in zip(dets, ok) if o]; uu, aa, cc = uv[ok], ab[ok], conf[ok]
        pk1, sc1 = fuse_grid(aa, cc); pk2, sc2 = scored_peaks(fl, dd, uu, aa, np.zeros((0, 2)))
        print(f"{name} (frames {frames}, dets {len(dd)}) h={h:2d}:  M1 {int((sc1 > thr['m1']).sum()):4d}   M2 {int((sc2 > thr['m2']).sum()):4d}")
