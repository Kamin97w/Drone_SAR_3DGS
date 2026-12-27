"""Download small windows of the Austrian national 1 m DTM (BEV ALS DTM, CC-BY 4.0) around the JKU flight sites
and use it with the KML GPS track to estimate camera height above the ground, hence metres per COLMAP unit.

The DEM windows are cached in data/dem/*.npz (git-ignored). Needs: pip install rasterio pyproj "affine==2.4.0"
Usage: python scripts/18_dem_scale.py
"""
import json, re, sys
from pathlib import Path
import numpy as np, rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

URL = "https://data.bev.gv.at/download/ALS/DTM/20240915/ALS_DTM_CRS3035RES50000mN2800000E4600000.tif"
SITES = {"F-site": (14.3305, 48.3330), "F0-site": (14.3030, 48.4212)}   # all F1-F11 / F0 flights; E4600000 N2800000 tile
HALF = 400.0
T = Transformer.from_crs(4326, 3035, always_xy=True)


def window(name, lon, lat):
    f = Path("data/dem") / f"{name}.npz"
    if not f.exists():
        x, y = T.transform(lon, lat)
        with rasterio.open(URL) as ds:
            w = from_bounds(x - HALF, y - HALF, x + HALF, y + HALF, ds.transform)
            a = ds.read(1, window=w).astype("float32"); tr = ds.window_transform(w)
        np.savez(f, dem=a, tr=np.array(tr)[:6], x0=x, y0=y)
    z = np.load(f); return z["dem"], z["tr"]


def sample(dem, tr, lon, lat):
    x, y = T.transform(lon, lat); col = (x - tr[2]) / tr[0]; row = (y - tr[5]) / tr[4]
    r0, c0 = np.floor(row).astype(int), np.floor(col).astype(int); fr, fc = row - r0, col - c0
    g = lambda r, c: dem[np.clip(r, 0, dem.shape[0] - 1), np.clip(c, 0, dem.shape[1] - 1)]
    return (g(r0, c0) * (1 - fr) * (1 - fc) + g(r0, c0 + 1) * (1 - fr) * fc + g(r0 + 1, c0) * fr * (1 - fc) + g(r0 + 1, c0 + 1) * fr * fc)


kml = Path("data/RAW_lowresRGB/_flights/SARAOS.kml").read_text(encoding="utf-8"); tr = {}
for d in re.split(r"<Document>", kml)[1:]:
    n = re.search(r"<name>([^<]*)</name>", d).group(1).split()[0]
    co = re.search(r"<coordinates>([^<]*)</coordinates>", d, re.S).group(1).split()
    tr[n] = np.array([[float(x) for x in c.split(",")] for c in co])
planes = json.load(open("outputs/ground_plane.json"))["flights"]
dems = {k: window(k.replace("-site", ""), *v) for k, v in SITES.items()}
print(f"{'flight':7s}{'DEM range (m)':>15s}{'slope deg':>10s}{'alt GPS':>9s}{'h above ground (takeoff-ref)':>30s}{'cam h units':>13s}{'m/unit (H1)':>13s}{'m/unit (H2)':>13s}{'m/unit 35m':>12s}")
out = {}
for f in [f"F{i}" for i in range(7)]:
    dem, t = dems["F0-site" if f == "F0" else "F-site"]; g = tr[f]
    sv = g[g[:, 2] > 0.7 * g[:, 2].max()]
    ground = sample(dem, t, sv[:, 0], sv[:, 1]); d0 = sample(dem, t, g[:1, 0], g[:1, 1])[0]
    h1 = d0 + sv[:, 2] - ground            # H1: altitude is relative to take-off point (at the first logged position)
    h2 = sv[:, 2]                          # H2: altitude is already above the ground below
    gy, gx = np.gradient(dem, abs(t[0])); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    cu = planes[f]["cam_height_units"]
    out[f] = dict(h1=float(np.median(h1)), h2=float(np.median(h2)), cam_units=cu, s1=float(np.median(h1) / cu), s2=float(np.median(h2) / cu))
    print(f"{f:7s}{ground.min():7.0f}-{ground.max():<6.0f}{np.median(sl):10.1f}{np.median(h2):9.1f}{np.percentile(h1,25):10.1f}/{np.median(h1):.1f}/{np.percentile(h1,75):.1f}{cu:13.2f}{out[f]['s1']:13.2f}{out[f]['s2']:13.2f}{35/cu:12.2f}")
json.dump(out, open("outputs/dem_scale.json", "w"), indent=1)
