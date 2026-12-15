"""M1 evaluation: naive per-image detections vs ground-plane fusion (no Bayes).

Usage: python scripts/06_eval_m1.py F0 F1 F2
Radius R is in COLMAP units (default 0.5, about 1.3-1.9 m under the 35 m assumption).
"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modules.fusion import Flight, fuse_grid, gt_labels, gt_people, match_ap, frame_index
from modules.io_detections import load_detections

import os
DET = Path(os.environ.get("DET_JSON", "data/YOLO/results/SARAOS/img/noAHE/SARAOS-img-noAHE_test.json"))
R = 0.5
HELD_OUT = "--held-out" in sys.argv   # plane fitted on even frames, evaluated on odd frames
NAMES = [a for a in sys.argv[1:] if not a.startswith("--")]

for name in NAMES:
    fl = Flight.load(name, Path('outputs/ground_plane_even.json')) if HELD_OUT else Flight.load(name)
    idx = frame_index(name)
    use = (lambda t: idx.get(t, 0) % 2 == 1) if HELD_OUT else (lambda t: True)
    dets = [d for d in load_detections(DET, flights={name}) if d.timestamp in fl.poses and use(d.timestamp)]
    stamps = [d.timestamp for d in dets]
    ab, ok = fl.to_ground(stamps, np.array([[d.u, d.v] for d in dets]))
    conf = np.array([d.conf for d in dets])[ok]; ab = ab[ok]; stamps = [s for s, o in zip(stamps, ok) if o]

    gs, _, gab = gt_labels(fl)
    keep = np.array([use(t) for t in gs], bool); gs = [t for t, k in zip(gs, keep) if k]; gab = gab[keep]
    people = gt_people(gab)
    # baseline: per-image detections vs that image's own labels, pooled over images
    tp_all, sc_all, n_gt = [], [], 0
    for s in set(stamps) | set(gs):
        pi = np.array([i for i, t in enumerate(stamps) if t == s], int)
        gi = np.array([i for i, t in enumerate(gs) if t == s], int)
        n_gt += len(gi)
        if len(pi) == 0: continue
        used = np.zeros(len(gi), bool)
        for i in pi[np.argsort(-conf[pi])]:
            hit = 0
            if len(gi):
                dd = np.linalg.norm(gab[gi] - ab[i], axis=1); dd[used] = np.inf
                j = dd.argmin()
                if dd[j] <= R: used[j] = True; hit = 1
            tp_all.append(hit); sc_all.append(conf[i])
    o = np.argsort(-np.array(sc_all)); tp = np.array(tp_all)[o]
    ctp = np.cumsum(tp); prec = ctp / np.arange(1, len(tp) + 1); rec = ctp / n_gt
    ap_img = float(np.sum(np.diff(np.r_[0, rec]) * prec))

    # M1: fuse all images, match to scene-level persons
    pk, sc = fuse_grid(ab, conf)
    _, _, ap_fused = match_ap(pk, sc, people, R)
    # naive scene-level (no fusion): every detection is a candidate, duplicates become FP
    _, _, ap_naive = match_ap(ab, conf, people, R)
    print(f"{name}: {len(dets)} dets, {len(gab)} GT labels -> {len(people)} persons (>=2 views)")
    print(f"   per-image AP@R={R}: {ap_img:.3f}   scene-level naive AP: {ap_naive:.3f}   fused (M1) AP: {ap_fused:.3f}")
