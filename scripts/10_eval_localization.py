"""Localisation accuracy: how close is the estimated position to the true person?

Compares, for persons found by M2, the position error (COLMAP units) of
  single-frame  : every individual detection near the person (no fusion)
  M2 peak       : centre of the grid cell
  mean          : mean of member ground points
  L2 LS         : multi-ray least squares (no robust weights)
  Huber-IRLS    : robust + quality weights + plane projection (adapted from Code.rar)
Plane/params fitted on even frames, evaluation on odd frames, F0-F6.
Usage: python scripts/10_eval_localization.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
src = open("scripts/08_eval_m2.py").read().split("# 1) LLR model")[0]
ns = {"__name__": "m2helpers", "__file__": str(Path("scripts/08_eval_m2.py").resolve())}; exec(compile(src, "m2helpers", "exec"), ns)
load, tp_flags, FLIGHTS, R = ns["load"], ns["tp_flags"], ns["FLIGHTS"], ns["R"]
from modules.bayes_filter import GridFilter, LLRModel
from modules.fusion import gt_people
from modules.localize import detection_rays, project_to_plane, solve_point

conf_all, tp_all = [], []
for n in FLIGHTS:
    fl, dets, uv, ab, gs, gab = load(n, 0)
    tp, c = tp_flags(dets, ab, gs, gab); conf_all.append(c); tp_all.append(tp)
llr = LLRModel.fit(np.concatenate(conf_all), np.concatenate(tp_all))

def m2_peaks(fl, dets, uv, ab, people):
    lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5
    hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5
    gf = GridFilter(fl, (lo, hi), rho=8, beta=0.0, llr=llr)
    by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    return gf.peaks(-1e9)

def run(parity, delta, rmem=0.4):
    errs = {k: [] for k in ["single", "peak", "mean", "l2", "huber"]}
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(parity, parity) if False else load(n, parity)
        people = gt_people(gab)
        st = [d.timestamp for d in dets]; conf = np.array([d.conf for d in dets])
        C, Rr, G, slant, ab2, ok = detection_rays(fl, st, uv)
        pk, sc = m2_peaks(fl, dets, uv, ab, people)
        used = np.zeros(len(people), bool)
        for i in np.argsort(-sc):                      # greedy match peaks -> persons
            dd = np.linalg.norm(people - pk[i], axis=1); dd[used] = np.inf; j = dd.argmin()
            if dd[j] > R: continue
            used[j] = True; gt = people[j]
            mem = np.flatnonzero(np.linalg.norm(ab - pk[i], axis=1) < rmem)
            if len(mem) < 3: continue
            errs["peak"].append(np.linalg.norm(pk[i] - gt))
            errs["single"] += list(np.linalg.norm(ab[mem] - gt, axis=1))
            errs["mean"].append(np.linalg.norm(ab[mem].mean(0) - gt))
            q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9)
            init = np.median(G[mem], axis=0)
            errs["l2"].append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], np.ones(len(mem)), init)) - gt))
            errs["huber"].append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], q, init, delta=delta)) - gt))
    return {k: np.array(v) for k, v in errs.items()}

import os
RMEM = float(os.environ.get("RMEM", 0.4))
best = None
for delta in (0.05, 0.1, 0.2, 0.4):
    e = run(0, delta, RMEM); m = np.median(e["huber"]); print(f"even-frame tune delta={delta}: median Huber error {m:.4f}", flush=True)
    if best is None or m < best[0]: best = (m, delta)
delta = best[1]; print("chosen delta", delta)
e = run(1, delta, RMEM)
print("\nHELD-OUT (odd frames): position error in COLMAP units (x ~3.3 gives metres under the 35 m assumption)")
print(f"{'method':14s}{'n':>6s}{'median':>9s}{'mean':>9s}{'p90':>9s}")
for k, name in [("single", "single-frame"), ("peak", "M2 grid peak"), ("mean", "mean of group"), ("l2", "L2 multi-ray"), ("huber", "Huber-IRLS")]:
    v = e[k]; print(f"{name:14s}{len(v):6d}{np.median(v):9.3f}{v.mean():9.3f}{np.percentile(v,90):9.3f}")
