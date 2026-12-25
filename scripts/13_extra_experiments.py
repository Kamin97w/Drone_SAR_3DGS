"""Extra experiments (held-out: parameters from even frames, results on odd frames, F0-F6).

  A  AP vs number of views N  (+ fit AP(N) = a N / (b + N))
  B  box centre vs box bottom-centre as the ground-contact pixel
  C  Huber localisation with detector confidence in the weight
  D  run time of the stages
  E  robustness to noise on the camera positions (sigma given in COLMAP units)
Usage: DET_JSON=... PYTHONPATH=. python scripts/13_extra_experiments.py A|B|C|D|E
"""
import dataclasses, os, sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
src = open("scripts/08_eval_m2.py").read().split("# 1) LLR model")[0]
ns = {"__name__": "m2helpers", "__file__": str(Path("scripts/08_eval_m2.py").resolve())}
exec(compile(src, "m2helpers", "exec"), ns)
load, tp_flags, run_m2, FLIGHTS, R = ns["load"], ns["tp_flags"], ns["run_m2"], ns["FLIGHTS"], ns["R"]
from modules.bayes_filter import GridFilter, LLRModel
from modules.fusion import frame_index, fuse_grid, gt_people, match_ap
from modules.localize import detection_rays, project_to_plane, solve_point

BETA, RHO = 0.0, 8          # chosen on even frames in 08_eval_m2.py


def fit_llr():
    c, t = [], []
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, 0)
        tp, cf = tp_flags(dets, ab, gs, gab); c.append(cf); t.append(tp)
    return LLRModel.fit(np.concatenate(c), np.concatenate(t))


def peaks_of(fl, dets, uv, ab, people, llr):
    lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5
    hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5
    gf = GridFilter(fl, (lo, hi), rho=RHO, beta=BETA, llr=llr)
    by = {}
    for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
    for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
    return gf.peaks(-1e9)


def match_peaks(pk, sc, people):
    """greedy peak->person matches in score order; returns [(peak index, person index)]"""
    used = np.zeros(len(people), bool); out = []
    for i in np.argsort(-sc):
        dd = np.linalg.norm(people - pk[i], axis=1); dd[used] = np.inf; j = dd.argmin()
        if dd[j] <= R: used[j] = True; out.append((i, j))
    return out


def exp_A(llr):
    from scipy.optimize import curve_fit
    Ns = [1, 2, 3, 5, 8, 12, 20, 32, 50, 80, 9999]; SEEDS = 4
    res = {N: [] for N in Ns}
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, 1); people = gt_people(gab)
        idx = frame_index(n); frames = sorted(t for t in fl.poses if idx.get(t, 0) % 2 == 1)
        st = np.array([d.timestamp for d in dets]); conf = np.array([d.conf for d in dets])
        for N in Ns:
            k = min(N, len(frames)); reps = 1 if N >= len(frames) else SEEDS; aps = []
            for s in range(reps):
                sel = set(np.random.default_rng(100 * s + N).choice(frames, k, replace=False)) if reps > 1 else set(frames)
                m = np.array([t in sel for t in st])
                if m.sum() < 1: aps.append((0, 0)); continue
                d2 = [d for d, mm in zip(dets, m) if mm]
                a1 = match_ap(*fuse_grid(ab[m], conf[m]), people, R)[2]
                a2 = run_m2(fl, d2, uv[m], ab[m], people, llr, BETA, RHO)
                aps.append((a1, a2))
            res[N].append((k, *np.mean(aps, 0)))
        print(n, "done", flush=True)
    print(f"\n{'N views':>8s}{'M1 AP':>9s}{'M2 AP':>9s}")
    xs, y1, y2 = [], [], []
    for N in Ns:
        a = np.array(res[N]); k = a[:, 0].mean()
        xs.append(k); y1.append(a[:, 1].mean()); y2.append(a[:, 2].mean())
        print(f"{k:8.0f}{y1[-1]:9.3f}{y2[-1]:9.3f}")
    f = lambda x, a, b: a * x / (b + x)
    for nm, y in (("M1", y1), ("M2", y2)):
        (a, b), _ = curve_fit(f, xs, y, p0=[1, 5], maxfev=10000)
        print(f"fit AP(N)=aN/(b+N) for {nm}: a={a:.3f} b={b:.2f}")


def exp_B(llr):
    print("ground-contact pixel: centre vs bottom-centre (y + h/2). Labels are centre-annotated, so this mainly measures the bias.")
    for mode in ("centre", "bottom"):
        aps, errs = [], []
        for n in FLIGHTS:
            fl, dets, uv, ab, gs, gab = load(n, 1); people = gt_people(gab)
            if mode == "bottom":
                uv = uv + np.array([[0.0, d.h / 2] for d in dets])
                ab, ok = fl.to_ground([d.timestamp for d in dets], uv)
                dets = [d for d, o in zip(dets, ok) if o]; uv, ab = uv[ok], ab[ok]
            pk, sc = peaks_of(fl, dets, uv, ab, people, llr)
            aps.append(match_ap(pk, sc, people, R)[2])
            errs += [np.linalg.norm(pk[i] - people[j]) for i, j in match_peaks(pk, sc, people)]
        e = np.array(errs)
        print(f"{mode:8s} mean M2 AP {np.mean(aps):.3f} | peak error median {np.median(e):.3f} p90 {np.percentile(e,90):.3f} (n={len(e)})")


def loc_errors(llr, parity, delta, rmem, wmode, perturb=None, mean_too=False):
    errs, means = [], []
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = load(n, parity); people = gt_people(gab)
        st = [d.timestamp for d in dets]; conf = np.array([d.conf for d in dets])
        if perturb is not None:
            rng = np.random.default_rng(7)
            fl.poses = {t: dataclasses.replace(p, C=p.C + rng.normal(0, perturb, 3)) for t, p in fl.poses.items()}
            ab, ok = fl.to_ground(st, uv)
            dets = [d for d, o in zip(dets, ok) if o]; uv, ab, conf = uv[ok], ab[ok], conf[ok]; st = [d.timestamp for d in dets]
        C, Rr, G, slant, _, ok = detection_rays(fl, st, uv)
        pk, sc = peaks_of(fl, dets, uv, ab, people, llr)
        for i, j in match_peaks(pk, sc, people):
            mem = np.flatnonzero(np.linalg.norm(ab - pk[i], axis=1) < rmem)
            if len(mem) < 3: continue
            q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9)
            if wmode == "conf": q = q * conf[mem]
            elif wmode == "sqrt": q = q * np.sqrt(conf[mem])
            init = np.median(G[mem], axis=0)
            errs.append(np.linalg.norm(project_to_plane(fl, solve_point(C[mem], Rr[mem], q, init, delta=delta)) - people[j]))
            means.append(np.linalg.norm(ab[mem].mean(0) - people[j]))
    return np.array(errs), np.array(means)


def tuned(llr, rmem, wmode, perturb=None):
    best = None
    for delta in (0.05, 0.1, 0.2, 0.4):
        e, _ = loc_errors(llr, 0, delta, rmem, wmode, perturb)
        if best is None or np.median(e) < best[0]: best = (np.median(e), delta)
    return best[1]


def exp_C(llr):
    for rmem in (0.4, 1.0):
        print(f"\ngroup radius {rmem}  (odd frames, delta tuned on even frames)")
        print(f"{'weight':16s}{'delta':>6s}{'n':>5s}{'median':>9s}{'p90':>9s}")
        for wmode, label in (("q", "q (as paper)"), ("conf", "q x conf"), ("sqrt", "q x sqrt(conf)")):
            d = tuned(llr, rmem, wmode); e, m = loc_errors(llr, 1, d, rmem, wmode)
            print(f"{label:16s}{d:6.2f}{len(e):5d}{np.median(e):9.3f}{np.percentile(e,90):9.3f}")
        print(f"{'plain mean':16s}{'':6s}{len(m):5d}{np.median(m):9.3f}{np.percentile(m,90):9.3f}")


def exp_E(llr):
    print("noise on camera centres, sigma in COLMAP units (~metres = units x 3.3 under the 35 m assumption)")
    print(f"{'sigma':>7s}{'~cm':>6s}{'M2 AP':>8s}{'Huber med':>11s}{'Huber p90':>11s}{'mean med':>10s}")
    for s in (0.0, 0.03, 0.06, 0.09, 0.15):
        aps = []
        for n in FLIGHTS:
            fl, dets, uv, ab, gs, gab = load(n, 1); people = gt_people(gab)
            if s > 0:
                rng = np.random.default_rng(7)
                fl.poses = {t: dataclasses.replace(p, C=p.C + rng.normal(0, s, 3)) for t, p in fl.poses.items()}
                ab, ok = fl.to_ground([d.timestamp for d in dets], uv)
                dets = [d for d, o in zip(dets, ok) if o]; uv, ab = uv[ok], ab[ok]
            pk, sc = peaks_of(fl, dets, uv, ab, people, llr); aps.append(match_ap(pk, sc, people, R)[2])
        d = tuned(llr, 0.4, "q", s or None); e, m = loc_errors(llr, 1, d, 0.4, "q", s or None)
        print(f"{s:7.2f}{s*330:6.0f}{np.mean(aps):8.3f}{np.median(e):11.3f}{np.percentile(e,90):11.3f}{np.median(m):10.3f}", flush=True)


def exp_D(llr):
    n = "F2"; fl, dets, uv, ab, gs, gab = load(n, 1); people = gt_people(gab)
    nf = len({d.timestamp for d in dets})
    t0 = time.perf_counter(); pk, sc = peaks_of(fl, dets, uv, ab, people, llr); t1 = time.perf_counter()
    print(f"{n}: M2 over {nf} frames with {len(dets)} detections: {1e3*(t1-t0):.0f} ms total = {1e3*(t1-t0)/nf:.1f} ms/frame")
    st = [d.timestamp for d in dets]; C, Rr, G, slant, _, _ = detection_rays(fl, st, uv)
    mem = np.flatnonzero(np.linalg.norm(ab - people[0], axis=1) < 0.4)
    q = np.abs(Rr[mem] @ fl.n) / np.maximum(slant[mem], 1e-9); init = np.median(G[mem], axis=0)
    t0 = time.perf_counter()
    for _ in range(200): solve_point(C[mem], Rr[mem], q, init, delta=0.1)
    print(f"M3 Huber-IRLS on {len(mem)} rays: {1e3*(time.perf_counter()-t0)/200:.3f} ms per person")
    try:
        import cv2, torch
        sys.path.insert(0, "third_party_YOLOX")
        from yolox.data.data_augment import ValTransform
        from yolox.exp import get_exp
        from yolox.utils import postprocess
        exp = get_exp("exps/yolox_s_sar.py", None); model = exp.get_model().cuda().eval()
        model.load_state_dict(torch.load("outputs/yolox/yolox_s_sar/best_ckpt.pth", map_location="cuda", weights_only=False)["model"])
        files = sorted(Path("data/YOLO/data/SARAOS/img/TEST/F2").glob("orig_????????_??????.png"))[:120]
        prep = ValTransform(legacy=False)
        xs = [torch.from_numpy(prep(cv2.imread(str(p)), None, (512, 512))[0]).float()[None].cuda() for p in files]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x in xs[:20]: model(x)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for x in xs: postprocess(model(x).float(), 1, 0.0001, 0.45)
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / len(xs)
        print(f"YOLOX-s fp16, batch 1, incl. NMS, RTX 4050 Laptop: {1e3*dt:.1f} ms/image = {1/dt:.0f} FPS (image already in memory)")
    except Exception as ex:
        print("YOLOX timing skipped:", repr(ex)[:200])


if __name__ == "__main__":
    which = sys.argv[1].upper()
    llr = fit_llr()
    {"A": exp_A, "B": exp_B, "C": exp_C, "D": exp_D, "E": exp_E}[which](llr)
