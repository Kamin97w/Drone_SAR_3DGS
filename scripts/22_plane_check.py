"""Is the back-projection offset (F3/F4/F6) a plane/pose problem or a detector problem?
Project the mean of each person's LABEL ground hits back into frames and compare with the label boxes (no detector involved)."""
import importlib.util, os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
os.environ.setdefault("DET_JSON", "outputs/yolox/yolox_test_noAHE.json")
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("extra13", ROOT / "scripts" / "13_extra_experiments.py")
X = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(X)
from modules.fusion import gt_people, gt_labels
from scipy.cluster.hierarchy import fcluster, linkage
LAB = Path("data/YOLO/data/SARAOS/img/TEST")
print("flight | persons | label-hit spread within person (units, median) | px error of label-mean projection: median p90 | plane tilt deg | cam height")
for n in X.FLIGHTS:
    fl, dets, uv, ab, gs, gab = X.load(n, 1)
    people = gt_people(gab)
    lab = fcluster(linkage(gab, "single"), 0.3, "distance")
    spread = []
    for c in np.unique(lab):
        m = gab[lab == c]
        if len(m) >= 2: spread.append(np.median(np.linalg.norm(m - m.mean(0), axis=1)))
    pts = people[:, :1] * fl.e1 + people[:, 1:2] * fl.e2 + fl.d * fl.n
    errs = []
    for t in sorted(set(gs)):
        f = LAB / n / f"orig_{t}.txt"
        if not f.exists() or f.stat().st_size == 0: continue
        b = np.loadtxt(f, ndmin=2); p = fl.poses[t]
        Xc = (pts - p.C) @ p.R_c2w; u = fl.cam.project(Xc); vis = (Xc[:, 2] > 0) & (u >= 0).all(1) & (u < 512).all(1)
        for a in u[vis]: errs.append(np.min(np.hypot(b[:, 1] * 512 - a[0], b[:, 2] * 512 - a[1])))
    e = np.array(errs); tilt = np.degrees(np.arccos(abs(fl.n[2]))) if False else np.degrees(np.arccos(np.clip(abs(np.dot(fl.n, [0, 0, 1])), 0, 1)))
    ch = np.median([abs(fl.n @ fl.poses[t].C - fl.d) for t in fl.poses])
    print(f"{n} | {len(people)} | {np.median(spread):.3f} | {np.median(e):.1f} {np.percentile(e, 90):.1f} | {tilt:.1f} | {ch:.1f}")
