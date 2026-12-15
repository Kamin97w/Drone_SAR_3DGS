"""Read per-image thermal poses from the JKU AOS dataset.

`<flight>/poses/thermal_poses.json` holds, per image, a 3x4 matrix M3x4 = [R | t]
in COLMAP convention (world-to-camera: X_cam = R @ X + t). Verified against the
quaternions in `poses/COLMAP/images.txt` (RGB camera, max diff ~1e-8).
We convert to the project convention (camera-to-world: R_c2w, C).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Rectified thermal image: 512x512 px, 50.82 deg horizontal FOV (paper values).
THERMAL_SIZE = 512
THERMAL_FOV_DEG = 50.82


@dataclass(frozen=True)
class Pose:
    R_c2w: np.ndarray  # (3, 3)
    C: np.ndarray      # (3,) camera center in world coordinates


def pose_from_m3x4(m: np.ndarray) -> Pose:
    m = np.asarray(m, dtype=float).reshape(3, 4)
    R_w2c, t = m[:, :3], m[:, 3]
    R_c2w = R_w2c.T
    return Pose(R_c2w=R_c2w, C=-R_c2w @ t)


def load_thermal_poses(flight_dir: str | Path) -> dict[str, Pose]:
    """Return {timestamp: Pose}, e.g. key '20191004_091502' (no extension)."""
    path = Path(flight_dir) / "poses" / "thermal_poses.json"
    with open(path, "r", encoding="utf-8") as f:
        images = json.load(f)["images"]
    return {Path(im["imagefile"]).stem: pose_from_m3x4(im["M3x4"]) for im in images}
