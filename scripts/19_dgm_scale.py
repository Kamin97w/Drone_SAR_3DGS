"""Same estimate as 18_dem_scale.py but with the user's own DGM (data/dgm_10m.tif, 10 m, EPSG:31255).
Camera height above the ground below = take-off-referenced GPS altitude (H1) or GPS altitude as is (H2),
divided by the camera height in COLMAP units from the fitted ground plane -> metres per unit.
Usage: python scripts/19_dgm_scale.py
"""
import json, re
from pathlib import Path
import numpy as np, rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

SITES = {"F": (14.3305, 48.3330), "F0": (14.3030, 48.4212)}
kml = Path("data/RAW_lowresRGB/_flights/SARAOS.kml").read_text(encoding="utf-8"); tr = {}
for d in re.split(r"<Document>", kml)[1:]:
    n = re.search(r"<name>([^<]*)</name>", d).group(1).split()[0]
    co = re.search(r"<coordinates>([^<]*)</coordinates>", d, re.S).group(1).split()
    tr[n] = np.array([[float(x) for x in c.split(",")] for c in co])
planes = json.load(open("outputs/ground_plane.json"))["flights"]
bev = json.load(open("outputs/dem_scale.json"))
ds = rasterio.open("data/dgm_10m.tif"); T = Transformer.from_crs(4326, ds.crs, always_xy=True)
win = {}
for k, (lon, lat) in SITES.items():
    x, y = T.transform(lon, lat); w = from_bounds(x - 600, y - 600, x + 600, y + 600, ds.transform).round_offsets().round_lengths()
    win[k] = (ds.read(1, window=w), ds.window_transform(w))


def sample(k, lon, lat):
    dem, t = win[k]; x, y = T.transform(lon, lat); col = (x - t.c) / t.a - .5; row = (y - t.f) / t.e - .5
    r0, c0 = np.floor(row).astype(int), np.floor(col).astype(int); fr, fc = row - r0, col - c0
    return dem[r0, c0] * (1 - fr) * (1 - fc) + dem[r0, c0 + 1] * (1 - fr) * fc + dem[r0 + 1, c0] * fr * (1 - fc) + dem[r0 + 1, c0 + 1] * fr * fc


print(f"{'flight':7s}{'ground (m)':>13s}{'h above ground H1':>19s}{'cam h units':>13s}{'m/unit H1':>11s}{'m/unit H2':>11s}   {'BEV 1m H1':>10s}{'diff':>7s}")
out = {}
for f in [f"F{i}" for i in range(7)]:
    k = "F0" if f == "F0" else "F"; g = tr[f]; sv = g[g[:, 2] > 0.7 * g[:, 2].max()]
    ground = sample(k, sv[:, 0], sv[:, 1]); d0 = sample(k, g[:1, 0], g[:1, 1])[0]
    h1 = d0 + sv[:, 2] - ground; h2 = sv[:, 2]; cu = planes[f]["cam_height_units"]
    s1, s2 = float(np.median(h1) / cu), float(np.median(h2) / cu)
    out[f] = dict(h1=float(np.median(h1)), h2=float(np.median(h2)), cam_units=cu, s1=s1, s2=s2)
    print(f"{f:7s}{ground.min():6.0f}-{ground.max():<6.0f}{np.percentile(h1,25):8.1f}/{np.median(h1):.1f}/{np.percentile(h1,75):.1f}{cu:13.2f}{s1:11.2f}{s2:11.2f}   {bev[f]['s1']:10.2f}{s1 - bev[f]['s1']:+7.2f}")
s = np.array([out[f"F{i}"]["s1"] for i in range(1, 7)]); s2 = np.array([out[f"F{i}"]["s2"] for i in range(1, 7)])
print(f"\nF1-F6: metres per unit H1 mean {s.mean():.2f} (range {s.min():.2f}-{s.max():.2f}); H2 mean {s2.mean():.2f} (range {s2.min():.2f}-{s2.max():.2f}); 35 m assumption mean {np.mean([35/planes[f'F{i}']['cam_height_units'] for i in range(1,7)]):.2f}")
json.dump(out, open("outputs/dgm_scale.json", "w"), indent=1)
