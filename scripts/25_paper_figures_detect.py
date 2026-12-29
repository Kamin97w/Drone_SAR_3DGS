"""Run the trained YOLOX-s on thermal panels cropped from figures of two papers (arXiv 2105.04328, MDPI rs17093032).
Usage: python scripts/25_paper_figures_detect.py <panel_dir> <out.png> [conf=0.2] [ckpt]   (panels are *.png, GT boxes drawn in green in some of them)"""
import sys
from pathlib import Path
import os, cv2, numpy as np, torch, torchvision
sys.path.insert(0, "third_party_YOLOX")
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess
src, out = Path(sys.argv[1]), sys.argv[2]; CONF = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
ckpt = sys.argv[4] if len(sys.argv) > 4 else "outputs/yolox/yolox_s_sar/best_ckpt.pth"
TILE = int(os.environ.get('TILE', 0))   # 0 = whole panel; e.g. TILE=300 = tiles of 300 px enlarged to 512
exp = get_exp("exps/yolox_s_sar.py", None); model = exp.get_model().cuda().eval()
model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["model"]); prep = ValTransform(legacy=False); S = 512
tiles = []
for p in sorted(src.glob("*.png")):
    im = cv2.imread(str(p)); h, w = im.shape[:2]; s = min(S / h, S / w)
    dets = []                                   # (x1,y1,x2,y2,score) in panel pixels
    if TILE:                                    # overlapping tiles, each enlarged to 512 (people look bigger)
        st = max(TILE // 2, 1); ys = list(range(0, max(h - TILE, 0) + 1, st)); xs = list(range(0, max(w - TILE, 0) + 1, st))
        ys += [max(h - TILE, 0)] if ys[-1] != max(h - TILE, 0) else []; xs += [max(w - TILE, 0)] if xs[-1] != max(w - TILE, 0) else []
        boxes = [(x0, y0, min(TILE, w - x0), min(TILE, h - y0)) for y0 in ys for x0 in xs]
    else: boxes = [(0, 0, w, h)]
    for x0, y0, tw, th in boxes:
        sub = im[y0:y0 + th, x0:x0 + tw]; ss = min(S / th, S / tw)
        x = torch.from_numpy(prep(sub, None, (S, S))[0][None]).float().cuda()
        with torch.no_grad(): o = postprocess(model(x).float(), 1, CONF, 0.45)[0]
        if o is not None:
            for x1, y1, x2, y2, ob, cl, _ in o.cpu().numpy(): dets.append((x0 + x1 / ss, y0 + y1 / ss, x0 + x2 / ss, y0 + y2 / ss, ob * cl))
    if dets:
        d_ = torch.tensor(dets); keep = torchvision.ops.nms(d_[:, :4], d_[:, 4], 0.4); dets = [dets[i] for i in keep.tolist()]
    n = 0
    if True:
        for x1, y1, x2, y2, sc in dets:
            a, b, c, d = int(x1), int(y1), int(x2), int(y2); ob, cl = sc, 1.0
            cv2.rectangle(im, (a, b), (c, d), (0, 0, 255), max(2, w // 300)); n += 1
            cv2.putText(im, f"{ob*cl:.2f}", (a, max(b - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1200), (0, 0, 255), 2)
    print(p.name, im.shape[1], "x", im.shape[0], "detections >=", CONF, ":", n)
    t = cv2.resize(im, (480, int(480 * h / w))); cv2.putText(t, f"{p.stem} n={n}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2); tiles.append(t)
H = max(t.shape[0] for t in tiles); cols = 4; rows = []
for i in range(0, len(tiles), cols):
    r = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles[i:i + cols]]
    while len(r) < cols: r.append(np.zeros((H, 484, 3), np.uint8))
    rows.append(np.hstack(r))
cv2.imwrite(out, np.vstack(rows))
