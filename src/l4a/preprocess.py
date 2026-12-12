"""Windowed reading of S2 L2A COGs and the upstream 4-feature stack [B03, B04, SWI, AWEInsh]."""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from .stac import BANDS, decide_offset

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="6",
                GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                # 2026-11-28: a COG read hung >30 min on a stalled S3 socket; fail (and retry) instead of waiting forever
                GDAL_HTTP_TIMEOUT="120", GDAL_HTTP_CONNECTTIMEOUT="30", GDAL_HTTP_LOW_SPEED_TIME="60",
                GDAL_HTTP_LOW_SPEED_LIMIT="1")

# z-score statistics hard-coded in upstream inference/sentinel2.py
MEAN = [0.8787268, 0.82735807, 0.83017707, 3.2430584]
STD = [0.21624584, 0.22054778, 0.29350394, 0.8163332]


def window_for(ds, bounds, bounds_crs="EPSG:3031", margin_px=0):
    l, b, r, t = transform_bounds(bounds_crs, ds.crs, *bounds, densify_pts=21)
    w = from_bounds(l, b, r, t, ds.transform).round_offsets().round_lengths()
    w = Window(w.col_off - margin_px, w.row_off - margin_px, w.width + 2 * margin_px, w.height + 2 * margin_px)
    return w.intersection(Window(0, 0, ds.width, ds.height))


def read_dn(item, bounds, bounds_crs="EPSG:3031", margin_px=480, extra=()):
    """Read raw DN of the six bands (20 m bands bilinearly upsampled to the 10 m grid, as upstream
    upsample_raster does) on the native 10 m grid of the item's tile. Returns (dn dict, transform, crs)."""
    a = item["assets"]
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(a["green"]["href"]) as g:
            w = window_for(g, bounds, bounds_crs, margin_px)
            tr = g.window_transform(w)
            crs = g.crs
            H, W = int(w.height), int(w.width)
            gt = g.transform
        out = {}
        for k in list(BANDS) + list(extra):
            with rasterio.open(a[k]["href"]) as ds:
                if abs(ds.res[0] - 10) > 1:
                    w2 = from_bounds(*rasterio.windows.bounds(w, gt), ds.transform)
                    rs = Resampling.nearest if k == "scl" else Resampling.bilinear
                    out[k] = ds.read(1, window=w2, out_shape=(H, W), resampling=rs, boundless=True, fill_value=0)
                else:
                    out[k] = ds.read(1, window=w, boundless=True, fill_value=0)
    return out, tr, crs


def to_reflectance(dn, item):
    """DN -> BOA reflectance with NaN for DN == 0 (no data). Returns (refl dict, offset, reason)."""
    off, why = decide_offset(item, dn["swir16"])
    refl = {}
    for k in BANDS:
        x = dn[k].astype("float32")
        nod = x == 0
        x = x * 1e-4 + off
        x[nod] = np.nan
        refl[k] = x
    return refl, off, why


def features(s):
    """[B03, B04, SWI, AWEInsh] exactly as coded upstream (preprocessing/sentinel2.py):
    SWI = (B02 - B11) / (B02 + B11); AWEInsh = 4*(B03 - B11) - 0.25*B08 + 2.75*B12
    (note: upstream code, not Feyisa et al.'s bracketed form)."""
    B2, B3, B4, B8, B11, B12 = (s[k] for k in BANDS)
    with np.errstate(divide="ignore", invalid="ignore"):
        swi = (B2 - B11) / (B2 + B11)
    awei = 4 * (B3 - B11) - (0.25 * B8) + (2.75 * B12)
    return np.stack([B3, B4, swi, awei], -1).astype("float32")


def normalize(x):
    """Upstream z-score normalisation, NaN -> 0 afterwards."""
    x = np.array(x, dtype="float32", copy=True)
    for i in range(x.shape[-1]):
        x[..., i] = (x[..., i] - MEAN[i]) / STD[i]
    x[~np.isfinite(x)] = 0
    return x
