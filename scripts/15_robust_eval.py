"""Stricter evaluation than 08: leave-one-flight-out (LOFO) + confidence intervals.

For each held-out flight H in F0-F6:
  * the confidence->weight model (LLR) and the score threshold are learned ONLY on the other 6 flights;
  * evaluation on H's odd frames (same as before; H's ground plane still comes from its own labels, see limits).
beta, rho are fixed at the values chosen earlier (0.0, 8).
Reports per-flight AP (M1, M2), pooled precision/recall with Wilson 95% intervals,
a bootstrap interval over scenes for the mean AP, and the spread of AP over random 80% subsets of frames.
Usage: DET_JSON=... python scripts/15_robust_eval.py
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
from modules.bayes_filter import GridFilter, LLRModel
from modules.fusion import frame_index, fuse_grid, gt_people, match_ap

FL, R = X.FLIGHTS, X.R
cache = {}
def get(n, parity):
    if (n, parity) not in cache:
        fl, dets, uv, ab, gs, gab = X.load(n, parity)
        cache[(n, parity)] = dict(fl=fl, dets=dets, uv=uv, ab=ab, gs=gs, gab=gab, people=gt_people(gab),
                                  conf=np.array([d.conf for d in dets]))
    return cache[(n, parity)]


def run(D, llr, norm="raw", keep=None):
    """M2 peaks for a flight's data; keep = boolean mask over detections (frame subset)."""
    dets, uv, ab = D["dets"], D["uv"], D["ab"]
    if keep is not None:
        dets = [d for d, k in zip(dets, keep) if k]; uv, ab = uv[keep], ab[keep]
    people = D["people"]
    lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5; hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5
    gf = GridFilter(D["fl"], (lo, hi), rho=X.RHO, beta=X.BETA, llr=llr); by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    return gf.peaks(-1e9, norm=norm)


def fit_llr(flights):
    c, t = [], []
    for n in flights:
        for par in (0, 1):
            D = get(n, par); tp, cf = X.tp_flags(D["dets"], D["ab"], D["gs"], D["gab"]); c.append(cf); t.append(tp)
    return LLRModel.fit(np.concatenate(c), np.concatenate(t))


def f1_threshold(flights, llr):
    rows, n_gt = [], 0
    for n in flights:
        D = get(n, 0); n_gt += len(D["people"]); pk, sc = run(D, llr, "sqrt")
        hit = {i for i, _ in X.match_peaks(pk, sc, D["people"])}; rows += [(sc[i], i in hit) for i in range(len(sc))]
    rows.sort(key=lambda r: -r[0]); s = np.array([r[0] for r in rows]); h = np.array([r[1] for r in rows], float)
    tp = np.cumsum(h); p = tp / np.arange(1, len(h) + 1); r = tp / n_gt; f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(s[f1.argmax()])


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


res, TP, FP, NP = {}, 0, 0, 0
sub = {n: [] for n in FL}
for H in FL:
    others = [n for n in FL if n != H]
    llr = fit_llr(others); thr = f1_threshold(others, llr)
    D = get(H, 1); people = D["people"]
    m1 = match_ap(*fuse_grid(D["ab"], D["conf"]), people, R)[2]
    pk, sc = run(D, llr, "raw"); m2 = match_ap(pk, sc, people, R)[2]
    pk, sc = run(D, llr, "sqrt"); keep = sc > thr; hit = {i for i, _ in X.match_peaks(pk[keep], sc[keep], people)}
    tp, fp = len(hit), int(keep.sum()) - len(hit); TP += tp; FP += fp; NP += len(people)
    res[H] = (len(people), m1, m2, tp, fp, thr)
    idx = frame_index(H); frames = sorted(t for t in D["fl"].poses if idx.get(t, 0) % 2 == 1)
    st = np.array([d.timestamp for d in D["dets"]])
    for s in range(20):
        sel = set(np.random.default_rng(s).choice(frames, int(0.8 * len(frames)), replace=False))
        pk, sc = run(D, llr, "raw", np.array([t in sel for t in st])); sub[H].append(match_ap(pk, sc, people, R)[2])
    print(f"{H} done", flush=True)

print(f"\nDetections: {os.environ['DET_JSON']}")
print("LEAVE-ONE-FLIGHT-OUT (odd frames of the held-out flight)")
print(f"{'flight':6s}{'people':>7s}{'M1 AP':>8s}{'M2 AP':>8s}{'TP':>4s}{'FP':>4s}{'thr':>7s}{'AP 80% frames (mean±sd)':>26s}")
for H in FL:
    n, m1, m2, tp, fp, thr = res[H]; a = np.array(sub[H])
    print(f"{H:6s}{n:7d}{m1:8.3f}{m2:8.3f}{tp:4d}{fp:4d}{thr:7.2f}{a.mean():17.3f} ± {a.std():.3f}")
aps1 = np.array([res[H][1] for H in FL]); aps2 = np.array([res[H][2] for H in FL])
rng = np.random.default_rng(0); bs = lambda a: np.percentile([a[rng.integers(0, len(a), len(a))].mean() for _ in range(10000)], [2.5, 97.5])
print(f"\nmean AP  M1 {aps1.mean():.3f} (bootstrap over scenes 95%: {bs(aps1).round(3).tolist()})")
print(f"mean AP  M2 {aps2.mean():.3f} (bootstrap over scenes 95%: {bs(aps2).round(3).tolist()})")
subm = np.array([[sub[H][s] for H in FL] for s in range(20)]).mean(1)
print(f"mean AP M2 over 20 random 80%-frame subsets: {subm.mean():.3f} ± {subm.std():.3f}")
pl, ph = wilson(TP, TP + FP); rl, rh = wilson(TP, NP)
print(f"pooled operating point: TP {TP}, FP {FP}, persons {NP}")
print(f"  precision {TP/max(TP+FP,1):.3f} (Wilson 95%: {pl:.3f}-{ph:.3f})   recall {TP/NP:.3f} (Wilson 95%: {rl:.3f}-{rh:.3f})")
