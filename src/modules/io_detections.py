"""Read JKU YOLO detections (single-image JSON) as pixel boxes.

JSON entries look like
  {"filename": "./data/SARAOS/img/TEST/F0/orig_20191004_091507.png",
   "objects": [{"relative_coordinates": {center_x, center_y, width, height},
                "confidence": ...}]}
Coordinates are relative (0..1) to the image size. `*_conAHE.png` frames are the
contrast-enhanced duplicates and are skipped for the no-AHE results.
Nothing is filtered by confidence (the JSON threshold is already 0.0001).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SIZE = 512  # thermal_rect_meanAdj / detector input size

_NAME = re.compile(r"/(?P<flight>[FO]\d+)/orig_(?P<ts>\d{8}_\d{6})(?P<ahe>_conAHE)?\.png$")


@dataclass(frozen=True)
class Detection:
    flight: str
    timestamp: str       # matches keys of io_poses.load_thermal_poses
    u: float             # box center, pixels
    v: float
    w: float             # box size, pixels
    h: float
    conf: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.u - self.w / 2, self.v - self.h / 2,
                self.u + self.w / 2, self.v + self.h / 2)


def load_detections(
    json_path: str | Path,
    flights: set[str] | None = None,
    image_size: int = IMAGE_SIZE,
    include_conahe: bool = False,
) -> list[Detection]:
    with open(json_path, "r", encoding="utf-8") as f:
        frames = json.load(f)
    out: list[Detection] = []
    for fr in frames:
        m = _NAME.search(fr["filename"].replace("\\", "/"))
        if m is None:
            raise ValueError(f"Unrecognised filename: {fr['filename']}")
        if m["ahe"] and not include_conahe:
            continue
        if flights is not None and m["flight"] not in flights:
            continue
        for o in fr["objects"]:
            r = o["relative_coordinates"]
            out.append(Detection(
                flight=m["flight"], timestamp=m["ts"],
                u=r["center_x"] * image_size, v=r["center_y"] * image_size,
                w=r["width"] * image_size, h=r["height"] * image_size,
                conf=o["confidence"],
            ))
    return out


def to_array(dets: list[Detection]) -> np.ndarray:
    """(N, 5) array of u, v, w, h, conf."""
    return np.array([[d.u, d.v, d.w, d.h, d.conf] for d in dets], dtype=float).reshape(-1, 5)
