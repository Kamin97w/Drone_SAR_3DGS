"""Calibrate the ground plane for all evaluation flights.

Writes outputs/ground_plane.json        (fit on all labelled frames)
       outputs/ground_plane_even.json   (fit on even-indexed frames only; evaluate on odd)
Usage: python scripts/07_calibrate_all.py
"""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modules.calibrate import calibrate

FLIGHTS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7"]  # F9, F11 have no labelled persons
NOTE = ("Ground plane n.X=d in each flight's COLMAP frame (units NOT metric). Fitted by tightening "
        "GT-label ray clusters. metres_per_unit_assumed ASSUMES camera height 35 m above ground; unverified.")

for fname, keep in [("ground_plane.json", lambda s, i: True),
                    ("ground_plane_even.json", lambda s, i: i % 2 == 0)]:
    out = {"note": NOTE, "flights": {}}
    for fl in FLIGHTS:
        r = calibrate(fl, keep)
        r["metres_per_unit_assumed"] = round(35 / r["cam_height_units"], 2)
        out["flights"][fl] = r
        print(fname, fl, r, flush=True)
    Path("outputs", fname).write_text(json.dumps(out, indent=1))
