"""Does normalising the M2 score by the number of views fix the F11 false alarms?

For each score mode (raw / mean / sqrt): held-out AP on F0-F6 (odd frames), and the
number of peaks above a threshold fixed on F0-F6 EVEN frames (F1-optimal), counted on the
person-free scenes F9 and F11 for assumed camera heights 8/10/12 units.
Usage: python scripts/11_normalize_m2.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
src = open("scripts/08_eval_m2.py").read().split("# 1) LLR model")[0]
ns = {"__name__": "m2helpers", "__file__": str(Path("scripts/08_eval_m2.py").resolve())}; exec(compile(src, "m2helpers", "exec"), ns)
load, tp_flags, FLIGHTS, R, DET = ns["load"], ns["tp_flags"], ns["FLIGHTS"], ns["R"], ns["DET"]
from modules.bayes_filter import GridFilter, LLRModel
from modules.camera import PinholeCamera
from modules.fusion import Flight, gt_people, match_ap
from modules.io_detections import load_detections
from modules.io_poses import THERMAL_FOV_DEG, load_thermal_poses

conf_all, tp_all = [], []
for n in FLIGHTS:
    fl, dets, uv, ab, gs, gab = load(n, 0)
    tp, c = tp_flags(dets, ab, gs, gab); conf_all.append(c); tp_all.append(tp)
llr = LLRModel.fit(np.concatenate(conf_all), np.concatenate(tp_all))

def filt(fl, dets, uv, ab, people):
    if len(people):
        lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5; hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5
    else:
        lo = np.percentile(ab, .5, 0) - .5; hi = np.percentile(ab, 99.5, 0) + .5
    gf = GridFilter(fl, (lo, hi), rho=8, beta=0.0, llr=llr); by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    return gf

def f1_threshold(parity, mode):
    rows, n_gt = [], 0
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, parity); people = gt_people(gab); n_gt += len(people)
        pk, sc = filt(fl, dets, uv, ab, people).peaks(-1e9, norm=mode)
        used = np.zeros(len(people), bool)
        for i in np.argsort(-sc):
            dd = np.linalg.norm(people - pk[i], axis=1); dd[used] = np.inf; j = dd.argmin(); hit = dd[j] <= R
            if hit: used[j] = True
            rows.append((sc[i], hit))
    rows.sort(key=lambda x: -x[0]); s = np.array([x[0] for x in rows]); h = np.array([x[1] for x in rows], float)
    tp = np.cumsum(h); prec = tp / np.arange(1, len(h) + 1); rec = tp / n_gt; f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); k = f1.argmax()
    return s[k], prec[k], rec[k]

def pr_at(parity, mode, thr):
    tp = fp = n_gt = 0
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, parity); people = gt_people(gab); n_gt += len(people)
        pk, sc = filt(fl, dets, uv, ab, people).peaks(thr, norm=mode)
        used = np.zeros(len(people), bool)
        for i in np.argsort(-sc):
            dd = np.linalg.norm(people - pk[i], axis=1); dd[used] = np.inf; j = dd.argmin()
            if dd[j] <= R: used[j] = True; tp += 1
            else: fp += 1
    return tp / max(tp + fp, 1), tp / n_gt

def held_out_ap(mode):
    aps = []
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, 1); people = gt_people(gab)
        pk, sc = filt(fl, dets, uv, ab, people).peaks(-1e9, norm=mode)
        aps.append(match_ap(pk, sc, people, R)[2])
    return np.mean(aps)

empty = {}
for name in ["F9", "F11"]:
    poses = load_thermal_poses(f"data/RAW_lowresRGB/{name}")
    dets = [d for d in load_detections(DET, flights={name}) if d.timestamp in poses]
    n = np.array([0, 0, 1.0]); e1 = np.cross(n, [0, 1, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    zc = np.median([p.C[2] for p in poses.values()]); cam = PinholeCamera.from_fov(512, 512, THERMAL_FOV_DEG)
    empty[name] = (poses, dets, n, e1, e2, zc, cam)

print(f"{'mode':6s} {'AP odd':>7s} {'thr(even)':>10s} {'P odd':>6s} {'R odd':>6s} | false alarms  F9 h=8/10/12   F11 h=8/10/12")
for mode in ("raw", "mean", "sqrt"):
    thr, _, _ = f1_threshold(0, mode); ap = held_out_ap(mode); p, r = pr_at(1, mode, thr); fa = {}
    for name, (poses, dets, n, e1, e2, zc, cam) in empty.items():
        cnt = []
        for h in (8, 10, 12):
            fl = Flight(name, poses, n, zc + h, e1, e2, cam)
            uv = np.array([[d.u, d.v] for d in dets]); ab, ok = fl.to_ground([d.timestamp for d in dets], uv)
            dd = [d for d, o in zip(dets, ok) if o]
            pk, sc = filt(fl, dd, uv[ok], ab[ok], np.zeros((0, 2))).peaks(-1e9, norm=mode)
            cnt.append(int((sc > thr).sum()))
        fa[name] = cnt
    print(f"{mode:6s} {ap:7.3f} {thr:10.3f} {p:6.2f} {r:6.2f} | {fa['F9']!s:>22s}   {fa['F11']!s:>14s}", flush=True)
