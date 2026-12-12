"""REMA v2.0 10 m (PGC, CC-BY-4.0) -> 2 per-pixel channels for the round-4 adapter arm, on any grid of EPSG:3031 pixel-centre coordinates.
 ch0 = depression depth  = clip(uniform_filter(dem, 61 px = 610 m) - dem, 0, 5 m) / 2.5      (lake basins are local depressions)
 ch1 = slope             = clip(50 * |grad(gaussian(dem, 3 px))|, 0, 3)                       (m/m x 50; shadows and flat shelf -> ~0)
NaN / no-data -> 0.  Tiles: id = (floor(y/1e5)+31)_(floor(x/1e5)+31), files data/rema/<id>_10m_v2.0_dem.tif (scripts/fetch_rema.sh)."""
import math, os
import numpy as np, rasterio
from scipy import ndimage as ndi
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
REMA = os.path.join(ROOT, "data", "rema")


def _sample(path, xs, ys):
    with rasterio.open(path) as s:
        t = s.transform; col = np.floor((xs - t.c) / t.a).astype(int); row = np.floor((ys - t.f) / t.e).astype(int)
        ok = (row >= 0) & (row < s.height) & (col >= 0) & (col < s.width); out = np.full(xs.shape, np.nan, "float32")
        if ok.any():
            r0, r1, c0, c1 = row[ok].min(), row[ok].max() + 1, col[ok].min(), col[ok].max() + 1
            w = s.read(1, window=((r0, r1), (c0, c1))).astype("float32"); w[w <= -9000] = np.nan; out[ok] = w[row[ok] - r0, col[ok] - c0]
    return out


def dem_on(xs, ys):
    """DEM (float32, NaN where missing) at coordinates xs, ys (any shape)."""
    out = np.full(xs.shape, np.nan, "float32"); tiles = set()
    for x, y in ((xs.min(), ys.min()), (xs.min(), ys.max()), (xs.max(), ys.min()), (xs.max(), ys.max())): tiles.add((math.floor(y / 1e5) + 31, math.floor(x / 1e5) + 31))
    for r, c in sorted(tiles):
        f = os.path.join(REMA, f"{r:02d}_{c:02d}_10m_v2.0_dem.tif")
        if not os.path.exists(f): continue
        v = _sample(f, xs, ys); m = np.isnan(out) & np.isfinite(v); out[m] = v[m]
    return out


def channels(dem):
    d = dem.copy(); fill = np.nanmean(d) if np.isfinite(d).any() else 0.0; bad = ~np.isfinite(d); d[bad] = fill
    dep = np.clip(ndi.uniform_filter(d, 61, mode="nearest") - d, 0, 5) / 2.5
    g = ndi.gaussian_filter(d, 3); gy, gx = np.gradient(g, 10.0); sl = np.clip(50 * np.hypot(gx, gy), 0, 3)
    e = np.stack([dep, sl], -1).astype("float32"); e[bad] = 0; return e
