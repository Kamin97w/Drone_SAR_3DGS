"""M2 (Bayes grid filter) vs M1 (confidence sum), calibrate on even frames, test on odd.

Even frames: ground plane (outputs/ground_plane_even.json), LLR model and (beta, rho) are
fitted/tuned. Odd frames: evaluation only. Flights F0-F6; F7 (31 images) is too small.
Usage: python scripts/08_eval_m2.py
"""
import itertools, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modules.bayes_filter import GridFilter, LLRModel
from modules.fusion import Flight, frame_index, fuse_grid, gt_labels, gt_people, match_ap
from modules.io_detections import load_detections

import os
DET = Path(os.environ.get("DET_JSON", "data/YOLO/results/SARAOS/img/noAHE/SARAOS-img-noAHE_test.json"))
FLIGHTS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6"]
R = 0.5


def load(name, parity):
    fl = Flight.load(name, Path("outputs/ground_plane_even.json"))
    idx = frame_index(name)
    use = lambda t: idx.get(t, 0) % 2 == parity
    dets = [d for d in load_detections(DET, flights={name}) if d.timestamp in fl.poses and use(d.timestamp)]
    uv = np.array([[d.u, d.v] for d in dets]); st = [d.timestamp for d in dets]
    ab, ok = fl.to_ground(st, uv)
    dets = [d for d, o in zip(dets, ok) if o]; uv, ab = uv[ok], ab[ok]
    gs, _, gab = gt_labels(fl)
    k = np.array([use(t) for t in gs], bool)
    gs, gab = [t for t, kk in zip(gs, k) if kk], gab[k]
    return fl, dets, uv, ab, gs, gab


def tp_flags(dets, ab, gs, gab):
    """Per-image matching of detections to that image's labels (ground distance <= R)."""
    tp = np.zeros(len(dets)); conf = np.array([d.conf for d in dets])
    by_gt = {}
    for i, t in enumerate(gs): by_gt.setdefault(t, []).append(i)
    by_det = {}
    for i, d in enumerate(dets): by_det.setdefault(d.timestamp, []).append(i)
    for t, di in by_det.items():
        gi = np.array(by_gt.get(t, []), int)
        if not len(gi): continue
        used = np.zeros(len(gi), bool)
        for i in sorted(di, key=lambda i: -conf[i]):
            dd = np.linalg.norm(gab[gi] - ab[i], axis=1); dd[used] = np.inf
            j = dd.argmin()
            if dd[j] <= R: used[j] = True; tp[i] = 1
    return tp, conf


def run_m2(fl, dets, uv, ab, people, llr, beta, rho):
    lo = np.minimum(np.percentile(ab, 0.5, 0), people.min(0)) - 0.5
    hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + 0.5
    gf = GridFilter(fl, (lo, hi), rho=rho, beta=beta, llr=llr)
    by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    pk, sc = gf.peaks(min_score=-1e9)
    return match_ap(pk, sc, people, R)[2]


def evaluate(parity, llr, beta, rho):
    out = {}
    for name in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(name, parity)
        people = gt_people(gab)
        conf = np.array([d.conf for d in dets])
        m1 = match_ap(*fuse_grid(ab, conf), people, R)[2]
        out[name] = (m1, run_m2(fl, dets, uv, ab, people, llr, beta, rho), len(people))
    return out


# 1) LLR model from even frames, pooled over flights
conf_all, tp_all = [], []
for name in FLIGHTS:
    fl, dets, uv, ab, gs, gab = load(name, 0)
    tp, conf = tp_flags(dets, ab, gs, gab); conf_all.append(conf); tp_all.append(tp)
llr = LLRModel.fit(np.concatenate(conf_all), np.concatenate(tp_all))
print("LLR bins:", np.round(llr.edges, 3).tolist(), "\n   w =", np.round(llr.w, 2).tolist())

# 2) tune (beta, rho) on even frames
best = None
for beta, rho in itertools.product([0.0, 0.05, 0.2], [8, 12]):
    r = evaluate(0, llr, beta, rho); m = np.mean([v[1] for v in r.values()])
    print(f"even-frame tune beta={beta} rho={rho}: mean M2 AP={m:.3f}", flush=True)
    if best is None or m > best[0]: best = (m, beta, rho)
_, beta, rho = best
print(f"chosen beta={beta}, rho={rho}")

# 3) report on odd frames
r = evaluate(1, llr, beta, rho)
print("\nHELD-OUT (odd frames)   flight  persons   M1 AP   M2 AP")
for n, (m1, m2, k) in r.items(): print(f"                        {n:6s}  {k:7d}   {m1:.3f}   {m2:.3f}")
print(f"                        mean            {np.mean([v[0] for v in r.values()]):.3f}   {np.mean([v[1] for v in r.values()]):.3f}")
