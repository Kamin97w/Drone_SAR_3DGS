"""Run YOLOX on the JKU TEST images (noAHE) and write detections in the JKU JSON format.

The JSON can be read by modules.io_detections.load_detections unchanged.
Usage: python scripts/12_yolox_infer_test.py [ckpt] [out.json]
"""
import json, sys
from pathlib import Path

import cv2, numpy as np, torch
sys.path.insert(0, "third_party_YOLOX")
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess

CKPT = sys.argv[1] if len(sys.argv) > 1 else "outputs/yolox/yolox_s_sar/best_ckpt.pth"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/yolox/yolox_test_noAHE.json")
ROOT = Path("data/YOLO/data/SARAOS/img/TEST")
CONF, NMS, SIZE, BATCH = 0.0001, 0.45, 512, 16

exp = get_exp("exps/yolox_s_sar.py", None)
model = exp.get_model().cuda().eval()
model.load_state_dict(torch.load(CKPT, map_location="cuda", weights_only=False)["model"])
prep = ValTransform(legacy=False)
files = sorted(p for p in ROOT.glob("*/orig_????????_??????.png"))
print(len(files), "test images")

frames = []
with torch.no_grad():
    for b in range(0, len(files), BATCH):
        chunk = files[b:b + BATCH]
        imgs = [cv2.imread(str(p)) for p in chunk]
        x = torch.from_numpy(np.stack([prep(im, None, (SIZE, SIZE))[0] for im in imgs])).float().cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
        out = postprocess(out.float(), 1, CONF, NMS)
        for p, im, o in zip(chunk, imgs, out):
            h, w = im.shape[:2]; objs = []
            if o is not None:
                o = o.cpu().numpy()
                s = min(SIZE / h, SIZE / w)            # ValTransform keeps aspect ratio (square here)
                for x1, y1, x2, y2, obj, cls, _ in o:
                    x1, y1, x2, y2 = x1 / s, y1 / s, x2 / s, y2 / s
                    objs.append({"class_id": 0, "name": "person", "relative_coordinates": {
                        "center_x": float((x1 + x2) / 2 / w), "center_y": float((y1 + y2) / 2 / h),
                        "width": float((x2 - x1) / w), "height": float((y2 - y1) / h)},
                        "confidence": float(obj * cls)})
            frames.append({"frame_id": len(frames) + 1,
                           "filename": f"./data/SARAOS/img/TEST/{p.parent.name}/{p.name}", "objects": objs})
        if (b // BATCH) % 40 == 0: print(b, "/", len(files), flush=True)
OUT.write_text(json.dumps(frames))
print("wrote", OUT, "boxes:", sum(len(f["objects"]) for f in frames))
