"""Table B1: per flight, thermal images, poses, detections and pose coverage.

Usage (from the project root):
    python scripts/01_table_b1.py
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modules.io_detections import load_detections  # noqa: E402
from modules.io_poses import load_thermal_poses     # noqa: E402

ROOT = Path("data")
RAW = ROOT / "RAW_lowresRGB"
DET = ROOT / "YOLO/results/SARAOS/img/noAHE/SARAOS-img-noAHE_test.json"
EVAL = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F9", "F11"]


def main() -> None:
    dets = load_detections(DET)
    n_det, frames = defaultdict(int), defaultdict(set)
    for d in dets:
        n_det[d.flight] += 1
        frames[d.flight].add(d.timestamp)

    print(f"{'flight':7s}{'images':>8s}{'poses':>7s}{'det frames':>12s}"
          f"{'no pose':>9s}{'detections':>12s}")
    for fl in EVAL:
        poses = load_thermal_poses(RAW / fl)
        n_img = len(list((RAW / fl / "thermal_rect_meanAdj").glob("*.tiff")))
        missing = len(frames[fl] - poses.keys())
        print(f"{fl:7s}{n_img:8d}{len(poses):7d}{len(frames[fl]):12d}"
              f"{missing:9d}{n_det[fl]:12d}")


if __name__ == "__main__":
    main()
