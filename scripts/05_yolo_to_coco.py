"""Convert JKU YOLO-txt labels (img, noAHE) to COCO json for YOLOX.

Images stay where they are; file_name is '<flight>/<image>.png' relative to
<root>/<split>/. Images with an empty label file are kept as negatives.
Output: data/YOLO/data/SARAOS/img/annotations/instances_{train,valid,test}.json

Usage: python scripts/05_yolo_to_coco.py
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path("data/YOLO/data/SARAOS/img")
SPLITS = {"train": "TRAIN", "valid": "VALID", "test": "TEST"}
SIZE = 512


def convert(split_dir: str) -> dict:
    images, anns = [], []
    for png in sorted((ROOT / split_dir).glob("*/orig_*.png")):
        if "conAHE" in png.name:
            continue
        w, h = SIZE, SIZE
        iid = len(images) + 1
        images.append({"id": iid, "file_name": f"{png.parent.name}/{png.name}", "width": w, "height": h})
        txt = png.with_suffix(".txt")
        if not txt.exists() or txt.stat().st_size == 0:
            continue
        for line in txt.read_text().split("\n"):
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = (float(x) for x in p[1:])
            bw, bh = bw * w, bh * h
            x, y = cx * w - bw / 2, cy * h - bh / 2
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1,
                         "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "person"}]}


def main() -> None:
    out = ROOT / "annotations"
    out.mkdir(exist_ok=True)
    for name, d in SPLITS.items():
        coco = convert(d)
        (out / f"instances_{name}.json").write_text(json.dumps(coco))
        print(f"{name}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")


if __name__ == "__main__":
    main()
