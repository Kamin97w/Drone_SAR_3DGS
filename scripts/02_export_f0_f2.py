"""Export detections and thermal poses of F0-F2 as CSV, to share with others.

Usage (from the project root):
    python scripts/02_export_f0_f2.py
Writes outputs/export_F0_F2/{detections.csv, poses_thermal.csv}.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modules.io_detections import load_detections  # noqa: E402
from modules.io_poses import load_thermal_poses     # noqa: E402

RAW = Path("data/RAW_lowresRGB")
DET = Path("data/YOLO/results/SARAOS/img/noAHE/SARAOS-img-noAHE_test.json")
OUT = Path("outputs/export_F0_F2")
FLIGHTS = ["F0", "F1", "F2"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    dets = load_detections(DET, flights=set(FLIGHTS))
    with open(OUT / "detections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["flight", "image", "u_center_px", "v_center_px", "width_px",
                    "height_px", "x1", "y1", "x2", "y2", "confidence"])
        for d in dets:
            x1, y1, x2, y2 = d.xyxy
            w.writerow([d.flight, f"{d.timestamp}.tiff", f"{d.u:.2f}", f"{d.v:.2f}",
                        f"{d.w:.2f}", f"{d.h:.2f}", f"{x1:.2f}", f"{y1:.2f}",
                        f"{x2:.2f}", f"{y2:.2f}", f"{d.conf:.6f}"])

    with open(OUT / "poses_thermal.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["flight", "image", "camera_center_x", "camera_center_y", "camera_center_z"]
                   + [f"R_c2w_{i}{j}" for i in range(3) for j in range(3)])
        for fl in FLIGHTS:
            for ts, p in load_thermal_poses(RAW / fl).items():
                w.writerow([fl, f"{ts}.tiff", *[f"{x:.6f}" for x in p.C],
                            *[f"{x:.8f}" for x in p.R_c2w.ravel()]])

    print(f"{len(dets)} detections -> {OUT / 'detections.csv'}")


if __name__ == "__main__":
    main()
