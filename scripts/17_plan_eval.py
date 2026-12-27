"""Evaluation following the Chuyen de plan (Tong_quan.md / process.md), adapted to data WITHOUT a DEM:
the ground is the plane fitted from labels and distances are COLMAP units, not metres.

TN1  2D detection on single images of the plan's test flights F2, F3, F6, F9 (IoU >= 0.2, conf >= 0.2)
TN2  single-target episodes on F2, F3, F6 (26 persons): level A (oracle: only detections matching the person's box,
     IoU >= 0.2) and level B (all detections within a gate, minus those matching OTHER persons, so false positives stay in).
     Estimators: best single frame, mean of ground hits, L2 multi-ray, Huber-IRLS + plane height. delta tuned on val flight F1.
TN3  camera-position noise sigma on the same episodes (level B)
Odd frames only (plane fitted on even frames), as in the other scripts.
Usage: DET_JSON=... python scripts/17_plan_eval.py
"""
import importlib.util, os, sys, warnings
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
os.environ.setdefault("DET_JSON", "outputs/yolox/yolox_test_noAHE.json")
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("extra13", ROOT / "scripts" / "13_extra_experiments.py")
X = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(X)
import dataclasses
from modules.fusion import LABELS, Flight, frame_index
from modules.io_detections import load_detections
from modules.localize import detection_rays, project_to_plane, solve_point

DET = Path(os.environ["DET_JSON"]); TEST = ["F2", "F3", "F6"]; GATE = 1.0; DELTAS = (0.05, 0.1, 0.3, 0.9)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-12)


def label_rows(flight):
    """per frame: list of label boxes (x1,y1,x2,y2) in pixels"""
    out = {}
    for p in sorted((LABELS / flight).glob("orig_????????_??????.txt")):
        a = np.loadtxt(p, ndmin=2) if p.stat().st_size else np.zeros((0, 5))
        out[p.stem[5:]] = [((r[1] - r[3] / 2) * 512, (r[2] - r[4] / 2) * 512, (r[1] + r[3] / 2) * 512, (r[2] + r[4] / 2) * 512) for r in a]
    return out


# ---------------------------------------------------------------- TN1
def tn1():
    print("\n=== TN1: 2D detection on single images (conf >= 0.2, IoU >= 0.2), all frames of the flight ===")
    print(f"{'flight':7s}{'GT boxes':>9s}{'dets':>6s}{'TP':>5s}{'FP':>5s}{'FN':>5s}{'P':>7s}{'R':>7s}{'F1':>7s}")
    T = [0, 0, 0, 0]
    for f in TEST + ["F9"]:
        lab = label_rows(f); dets = [d for d in load_detections(DET, flights={f}) if d.conf >= 0.2]
        by = {}
        for d in dets: by.setdefault(d.timestamp, []).append(d)
        tp = fp = 0; ngt = sum(len(v) for v in lab.values())
        for t, gts in lab.items():
            used = np.zeros(len(gts), bool)
            for d in sorted(by.get(t, []), key=lambda d: -d.conf):
                ious = [iou(d.xyxy, g) if not used[j] else 0 for j, g in enumerate(gts)]
                if ious and max(ious) >= 0.2: used[int(np.argmax(ious))] = True; tp += 1
                else: fp += 1
        n = tp + fp; fn = ngt - tp; P = tp / max(n, 1); Rr = tp / max(ngt, 1); F = 2 * P * Rr / max(P + Rr, 1e-9)
        T = [T[0] + ngt, T[1] + tp, T[2] + fp, T[3] + fn]
        print(f"{f:7s}{ngt:9d}{len(dets):6d}{tp:5d}{fp:5d}{fn:5d}{P:7.3f}{Rr:7.3f}{F:7.3f}")
    # pooled over the three flights WITH people
    print("(F9 has no people: every detection there is a false alarm)")


# ---------------------------------------------------------------- episodes
def build(flight, sigma=0.0):
    fl, dets, uv, ab, gs, gab = X.load(flight, 1)
    if sigma > 0:
        rng = np.random.default_rng(7)
        fl.poses = {t: dataclasses.replace(p, C=p.C + rng.normal(0, sigma, 3)) for t, p in fl.poses.items()}
        ab, ok = fl.to_ground([d.timestamp for d in dets], uv); dets = [d for d, o in zip(dets, ok) if o]; uv, ab = uv[ok], ab[ok]
    st = [d.timestamp for d in dets]; C, Rr, G, slant, _, _ = detection_rays(fl, st, uv)
    # persons from odd-frame labels (same clustering as gt_people), keep label membership
    lab = label_rows(flight); idx = frame_index(flight)
    stamps, boxes = [], []
    for t, bs in lab.items():
        if t in fl.poses and idx.get(t, 0) % 2 == 1:
            for b in bs: stamps.append(t); boxes.append(b)
    uvl = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
    abl, ok = Flight.to_ground(fl, stamps, uvl)
    stamps = [s for s, o in zip(stamps, ok) if o]; boxes = [b for b, o in zip(boxes, ok) if o]; abl = abl[ok]
    cl = fcluster(linkage(abl, "single"), 0.3, "distance"); persons = []
    for c in np.unique(cl):
        m = np.flatnonzero(cl == c)
        if len(m) >= 2: persons.append((abl[m].mean(0), {(stamps[i]): boxes[i] for i in m}))
    allbox = {}
    for pid, (_, bx) in enumerate(persons):
        for t, b in bx.items(): allbox.setdefault(t, []).append((pid, b))
    return dict(fl=fl, dets=dets, ab=ab, C=C, Rr=Rr, G=G, slant=slant, persons=persons, allbox=allbox, st=st)


def episodes(flights, level, deltas, sigma=0.0):
    out = {k: [] for k in ["single", "mean", "wmean", "l2"] + [f"h{d}" for d in deltas] + [f"hc{d}" for d in deltas]}; reproj = {k: [] for k in out}; n_ep = 0
    for f in flights:
        B = build(f, sigma); fl = B["fl"]
        for pid, (gt, own) in enumerate(B["persons"]):
            mem = []
            for i, d in enumerate(B["dets"]):
                t = d.timestamp
                if level == "A":
                    if t in own and iou(d.xyxy, own[t]) >= 0.2: mem.append(i)
                else:
                    if np.linalg.norm(B["ab"][i] - gt) < GATE:
                        others = [b for q, b in B["allbox"].get(t, []) if q != pid]
                        if not any(iou(d.xyxy, b) >= 0.2 for b in others): mem.append(i)
            mem = np.array(mem, int)
            if len(mem) < 3: continue
            n_ep += 1
            C, Rr, ab = B["C"][mem], B["Rr"][mem], B["ab"][mem]; q = np.abs(Rr @ fl.n) / np.maximum(B["slant"][mem], 1e-9)
            init = np.median(B["G"][mem], axis=0)
            def reproj_px(p_ab):
                P = p_ab[0] * fl.e1 + p_ab[1] * fl.e2 + fl.n * fl.d; e = []
                for i in mem:
                    p = fl.poses[B["dets"][i].timestamp]; Xc = (P - p.C) @ p.R_c2w
                    if Xc[2] <= 0.1: continue
                    e.append(np.hypot(fl.cam.fx * Xc[0] / Xc[2] + fl.cam.cx - B["dets"][i].u, fl.cam.fy * Xc[1] / Xc[2] + fl.cam.cy - B["dets"][i].v))
                return np.mean(e) if e else np.nan
            cf = np.array([B["dets"][i].conf for i in mem])
            ests = {"single": ab[np.argmax(cf)], "mean": ab.mean(0), "wmean": (ab * cf[:, None]).sum(0) / cf.sum(),
                    "l2": project_to_plane(fl, solve_point(C, Rr, np.ones(len(mem)), init))}
            for d in deltas:
                ests[f"h{d}"] = project_to_plane(fl, solve_point(C, Rr, q, init, delta=d))
                ests[f"hc{d}"] = project_to_plane(fl, solve_point(C, Rr, q * cf, init, delta=d))
            for k, e in ests.items(): out[k].append(np.linalg.norm(e - gt)); reproj[k].append(reproj_px(e))
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in reproj.items()}, n_ep


def stats(v): return f"{v.mean():7.3f}{np.median(v):8.3f}{np.sqrt((v ** 2).mean()):7.3f}{np.percentile(v, 90):7.3f}{np.percentile(v, 95):7.3f}"


def tn2():
    # delta tuned on the validation flight F1 (level B)
    ev, _, _ = episodes(["F1"], "B", DELTAS)
    bd = min(DELTAS, key=lambda d: np.median(ev[f"h{d}"])); bc = min(DELTAS, key=lambda d: np.median(ev[f"hc{d}"]))
    print(f"\n=== TN2: single-target episodes on {TEST} ===\ndelta tuned on validation flight F1: Huber {bd}, Huber with confidence {bc}")
    for level, title in (("A", "level A (oracle: only detections matching the person's box)"), ("B", f"level B (gate {GATE}, detections of other persons removed, false positives kept)")):
        e, r, n = episodes(TEST, level, DELTAS)
        print(f"\n{title}: {n} episodes (>= 3 rays)\n  {'estimator':28s}{'mean':>7s}{'median':>8s}{'RMSE':>7s}{'P90':>7s}{'P95':>7s}{'reproj px':>11s}")
        for k, name in (("single", "best single frame"), ("mean", "mean of ground hits"), ("wmean", "mean weighted by conf"), ("l2", "L2 multi-ray"), (f"h{bd}", f"Huber-IRLS + plane (delta {bd})"), (f"hc{bc}", f"Huber, weight q x conf (delta {bc})")):
            print(f"  {name:28s}{stats(e[k])}{np.nanmean(r[k]):11.2f}")
    return bd, bc


def tn3(bd, bc):
    print(f"\n=== TN3: camera-position noise (level B, delta {bd} / {bc}); sigma in COLMAP units (~cm only under the 35 m assumption) ===")
    print(f"{'sigma':>6s}{'~cm':>5s}  {'estimator':10s}{'mean':>7s}{'median':>8s}{'RMSE':>7s}{'P90':>7s}{'P95':>7s}{'reproj px':>11s}")
    for s in (0.0, 0.03, 0.06, 0.09, 0.15):
        e, r, _ = episodes(TEST, "B", (bd, bc), s)
        for k, name in (("mean", "mean"), ("l2", "L2"), (f"h{bd}", "Huber"), (f"hc{bc}", "Huber xconf")):
            print(f"{s:6.2f}{s*330:5.0f}  {name:10s}{stats(e[k])}{np.nanmean(r[k]):11.2f}")


if __name__ == "__main__":
    print("Detections:", DET); tn1(); bd, bc = tn2(); tn3(bd, bc)
