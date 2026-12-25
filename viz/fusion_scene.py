"""3D viewer (Viser) for the fusion pipeline on one JKU flight.

Shows, in the flight's COLMAP frame (units are NOT metres):
  grey plane      ground plane fitted from the labels
  frustums        thermal cameras of the flight (odd frames = held-out); the selected one shows its image
  coloured dots   detections projected onto the ground (colour = confidence)
  yellow rays     rays of the selected frame (camera -> ground), one per detection
  red spheres     ground-truth persons (from labels; used only to colour the result, never by the algorithm)
  green/orange    M2 peaks above the threshold: green = matches a real person (R = 0.5), orange = false alarm
Slider "N" replays the flight: M2 only sees the first N frames, so you can watch evidence accumulate.

Usage (repo root):  python viz/fusion_scene.py --flight F5     then open http://localhost:8080
        add --selftest to build the scene once and exit (no browser needed).
"""
import argparse, importlib.util, json, os, sys, threading, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.setdefault("DET_JSON", "outputs/yolox/yolox_test_noAHE.json")
sys.path.insert(0, str(ROOT / "src"))
import viser
import viser.transforms as vtf

spec = importlib.util.spec_from_file_location("extra13", ROOT / "scripts" / "13_extra_experiments.py")
X = importlib.util.module_from_spec(spec); sys.argv, _argv = ["x"], sys.argv; spec.loader.exec_module(X); sys.argv = _argv
from modules.bayes_filter import GridFilter

FLIGHTS, R = X.FLIGHTS, X.R
IMG_DIR = ROOT / "data/YOLO/data/SARAOS/img/TEST"
THR_CACHE = ROOT / "outputs" / "viz_threshold.json"


def make_gf(fl, ab, people, llr):
    lo = np.minimum(np.percentile(ab, .5, 0), people.min(0)) - .5
    hi = np.maximum(np.percentile(ab, 99.5, 0), people.max(0)) + .5
    return GridFilter(fl, (lo, hi), rho=X.RHO, beta=X.BETA, llr=llr)


def pooled_threshold(llr):
    """F1-optimal threshold on the sqrt-normalised M2 score, EVEN frames of F0-F6 (held-out from the odd frames shown)."""
    key = os.environ["DET_JSON"]
    if THR_CACHE.exists():
        c = json.load(open(THR_CACHE))
        if c.get("det") == key: return c["thr"]
    rows, n_gt = [], 0
    for n in FLIGHTS:
        fl, dets, uv, ab, gs, gab = X.load(n, 0); people = X.gt_people(gab); n_gt += len(people)
        gf = make_gf(fl, ab, people, llr); by = {}
        for i, d in enumerate(dets): by.setdefault(d.timestamp, []).append(i)
        for t in sorted(by): gf.update(t, uv[by[t]], np.array([dets[i].conf for i in by[t]]))
        pk, sc = gf.peaks(-1e9, norm="sqrt"); hit = {i for i, _ in X.match_peaks(pk, sc, people)}
        rows += [(sc[i], i in hit) for i in range(len(sc))]
    rows.sort(key=lambda r: -r[0]); s = np.array([r[0] for r in rows]); h = np.array([r[1] for r in rows], float)
    tp = np.cumsum(h); prec = tp / np.arange(1, len(h) + 1); rec = tp / n_gt; f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    thr = float(s[f1.argmax()]); THR_CACHE.parent.mkdir(exist_ok=True)
    json.dump({"det": key, "thr": thr}, open(THR_CACHE, "w")); return thr


class FlightData:
    def __init__(self, name, llr):
        self.name, self.llr = name, llr
        self.fl, self.dets, self.uv, self.ab, gs, gab = X.load(name, 1)
        self.people = X.gt_people(gab)
        idx = X.frame_index(name)
        self.frames = sorted(t for t in self.fl.poses if idx.get(t, 0) % 2 == 1)
        self.rank = {t: i for i, t in enumerate(self.frames)}
        self.by = {}
        for i, d in enumerate(self.dets): self.by.setdefault(d.timestamp, []).append(i)
        self.conf = np.array([d.conf for d in self.dets])
        self.det_rank = np.array([self.rank.get(d.timestamp, -1) for d in self.dets])
        self.P3 = self.to3d(self.ab)
        self.gf, self.done = None, 0
        fl = self.fl
        Cs = np.array([fl.poses[t].C for t in self.frames])
        self.up = fl.n if (Cs @ fl.n).mean() - fl.d > 0 else -fl.n

    def to3d(self, ab):
        fl = self.fl
        return ab[:, :1] * fl.e1 + ab[:, 1:] * fl.e2 + fl.n * fl.d

    def advance(self, n):
        """M2 state after the first n frames (incremental forward, rebuild backwards)."""
        if self.gf is None or n < self.done:
            self.gf = make_gf(self.fl, self.ab, self.people, self.llr); self.done = 0
        for t in self.frames[self.done:n]:
            ii = self.by.get(t, [])
            if ii: self.gf.update(t, self.uv[ii], self.conf[ii])
        self.done = n
        return self.gf


def ramp(c):
    """confidence -> colour (blue-grey low, yellow high)"""
    t = np.clip(np.sqrt(np.asarray(c, float)), 0, 1)[:, None]
    return (np.array([90, 100, 190]) * (1 - t) + np.array([255, 215, 0]) * t).astype(np.uint8)


class Viewer:
    def __init__(self, flight, port, thr):
        self.llr = X.fit_llr(); self.thr0 = thr
        self.server = viser.ViserServer(port=port)
        self.lock = threading.RLock(); self.busy = False
        self.data = None
        g = self.server.gui
        self.dd = g.add_dropdown("Chuyến bay", FLIGHTS, initial_value=flight)
        self.s_n = g.add_slider("N: số ảnh M2 đã thấy", 1, 100, 1, 100)
        self.s_thr = g.add_slider("Ngưỡng điểm M2", 0.0, 60.0, 0.1, thr)
        self.s_conf = g.add_slider("Chỉ hiện detection có conf ≥", 0.0, 1.0, 0.01, 0.05)
        self.s_sel = g.add_slider("Xem tia + ảnh của khung số", 0, 99, 1, 0)
        self.c_cam = g.add_checkbox("Hiện camera", True); self.c_pts = g.add_checkbox("Hiện detection trên mặt đất", True)
        self.c_ray = g.add_checkbox("Hiện tia của khung đang chọn", True); self.c_gt = g.add_checkbox("Hiện người thật (đỏ)", True)
        self.md = g.add_markdown("…")
        g.add_markdown("**Cách đọc:** kéo N từ nhỏ đến lớn để xem bằng chứng tích lũy; càng nhiều ảnh, đỉnh xanh càng rõ và đỉnh cam (báo nhầm) càng ít. "
                       "Đơn vị là đơn vị COLMAP của chuyến bay, *không phải mét*.")
        for h in (self.s_n, self.s_thr, self.s_conf, self.s_sel, self.c_cam, self.c_pts, self.c_ray, self.c_gt):
            h.on_update(lambda _e: self.refresh())
        self.dd.on_update(lambda _e: self.load_flight(self.dd.value))
        self.server.on_client_connect(self.on_client)
        self.cam_handles, self.sel_prev = [], None
        self.load_flight(flight)

    # ---------------------------------------------------------------- scene
    def on_client(self, client):
        try:
            d = self.data; c = self.centre(); h = float(np.ptp(d.ab, axis=0).max()) * 0.9
            client.camera.up_direction = tuple(d.up)
            client.camera.position = tuple(c + d.up * h - d.fl.e2 * h * 0.55); client.camera.look_at = tuple(c)
        except Exception as ex:
            print("camera init skipped:", ex)

    def centre(self):
        d = self.data; return d.to3d(np.median(d.ab, axis=0, keepdims=True))[0]

    def load_flight(self, name):
        with self.lock:
            self.busy = True
            print("loading", name, flush=True)
            d = self.data = FlightData(name, self.llr); sc = self.server.scene
            sc.reset(); sc.set_up_direction(tuple(d.up))
            lo, hi = np.percentile(d.ab, 1, 0) - 1, np.percentile(d.ab, 99, 0) + 1
            q = d.to3d(np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]))
            sc.add_mesh_simple("/ground", q, np.array([[0, 1, 2], [0, 2, 3]]), color=(70, 78, 90), opacity=0.35, side="double")
            fov = 2 * np.arctan(256 / d.fl.cam.fx)
            self.cam_handles = []
            for i, t in enumerate(d.frames):
                p = d.fl.poses[t]
                self.cam_handles.append(sc.add_camera_frustum(f"/cams/{i}", fov=fov, aspect=1.0, scale=0.5, thickness=0.01,
                                                              wxyz=vtf.SO3.from_matrix(p.R_c2w).wxyz, position=p.C, color=(110, 110, 110)))
            self.gt_handles = [sc.add_icosphere(f"/gt/{k}", radius=0.1, color=(230, 40, 40), position=tuple(p))
                               for k, p in enumerate(d.to3d(d.people))]
            self.peak_handles, self.sel_prev = [], None
            nf = len(d.frames)
            self.s_n.max = nf; self.s_n.value = nf; self.s_sel.max = nf - 1; self.s_sel.value = 0
            self.busy = False
        self.refresh()
        for cl in self.server.get_clients().values(): self.on_client(cl)

    def refresh(self):
        if self.busy: return
        with self.lock:
            d, sc = self.data, self.server.scene
            n = int(self.s_n.value); n = max(1, min(n, len(d.frames)))
            gf = d.advance(n)
            # camera visibility + selected frame
            sel = int(min(self.s_sel.value, n - 1))
            for i, h in enumerate(self.cam_handles): h.visible = bool(self.c_cam.value and i < n)
            if sel != self.sel_prev:
                for i, img in ((self.sel_prev, None), (sel, True)):
                    if i is None: continue
                    p = d.fl.poses[d.frames[i]]; kw = {}
                    if img:
                        try:
                            from PIL import Image
                            kw["image"] = np.asarray(Image.open(IMG_DIR / d.name / f"orig_{d.frames[i]}.png").convert("RGB").resize((256, 256)))
                        except Exception:
                            pass
                    self.cam_handles[i] = sc.add_camera_frustum(
                        f"/cams/{i}", fov=2 * np.arctan(256 / d.fl.cam.fx), aspect=1.0, scale=0.5 if not img else 0.9,
                        thickness=0.01 if not img else 0.03, wxyz=vtf.SO3.from_matrix(p.R_c2w).wxyz, position=p.C,
                        color=(110, 110, 110) if not img else (255, 255, 255), **kw)
                    self.cam_handles[i].visible = bool(self.c_cam.value and i < n)
                self.sel_prev = sel
            # detections on the ground (frames < n, conf >= slider)
            m = (d.det_rank >= 0) & (d.det_rank < n) & (d.conf >= self.s_conf.value)
            if self.c_pts.value and m.any():
                sc.add_point_cloud("/dets", d.P3[m], ramp(d.conf[m]), point_size=0.05, point_shape="circle")
            else:
                sc.add_point_cloud("/dets", np.zeros((1, 3)), np.zeros((1, 3), np.uint8), point_size=0.0001)
            # rays of the selected frame
            ii = [i for i in d.by.get(d.frames[sel], []) if d.conf[i] >= self.s_conf.value]
            if self.c_ray.value and ii:
                C = d.fl.poses[d.frames[sel]].C
                pts = np.stack([np.tile(C, (len(ii), 1)), d.P3[ii]], 1)
                col = np.repeat(ramp(d.conf[ii])[:, None, :], 2, axis=1)
                sc.add_line_segments("/rays", pts, col, thickness=0.01)
            else:
                sc.add_line_segments("/rays", np.zeros((1, 2, 3)), np.zeros((1, 2, 3), np.uint8), thickness=0.0001)
            for h in self.gt_handles: h.visible = bool(self.c_gt.value)
            # M2 peaks above the threshold
            pk, s = gf.peaks(float(self.s_thr.value), norm="sqrt")
            hit = {i for i, _ in X.match_peaks(pk, s, d.people)} if len(pk) else set()
            for h in self.peak_handles: h.remove()
            self.peak_handles = []
            P = d.to3d(pk) if len(pk) else np.zeros((0, 3))
            for k in np.argsort(-s)[:60]:
                col = (40, 200, 90) if k in hit else (255, 140, 0)
                self.peak_handles.append(sc.add_icosphere(f"/peaks/{k}", radius=0.16, color=col, position=tuple(P[k]), opacity=0.85))
                self.peak_handles.append(sc.add_label(f"/peaks/{k}_l", f"{s[k]:.1f}", position=tuple(P[k] + d.up * 0.4)))
            tp, fp = len(hit), len(pk) - len(hit)
            self.stats = dict(n=n, peaks=len(pk), tp=tp, fp=fp, people=len(d.people), dets=int(m.sum()))
            self.md.content = (f"**{d.name}** (ảnh lẻ, held-out) — M2 đã thấy **{n}/{len(d.frames)}** ảnh  \n"
                               f"Đỉnh vượt ngưỡng: **{len(pk)}** → trùng người thật: **{tp}/{len(d.people)}**, báo nhầm: **{fp}**  \n"
                               f"Detection hiển thị: {int(m.sum())}  |  khung đang xem: {sel} ({len(ii)} detection)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--flight", default="F5"); ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    llr = X.fit_llr(); thr = pooled_threshold(llr); print(f"threshold (sqrt score, F1-optimal on even frames F0-F6): {thr:.2f}", flush=True)
    v = Viewer(a.flight, a.port, thr)
    if a.selftest:
        for n in (5, 30, len(v.data.frames)):
            v.s_n.value = n; v.refresh(); print(v.stats)
        v.s_n.value = 10; v.s_sel.value = 3; v.refresh(); print("backwards ok", v.stats)
        v.dd.value = "F0"; v.load_flight("F0"); print("F0", v.stats)
        v.server.stop(); print("selftest ok"); return
    print(f"Open http://localhost:{a.port}   (Ctrl+C to stop)", flush=True)
    while True: time.sleep(10)


if __name__ == "__main__":
    main()
