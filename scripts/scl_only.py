"""Write <date>_scl.tif (ESA SCL class, 0 = no data) on a shelf grid for dates mapped before map_nivlisen.py
saved SCL (Nivlisen 2023-2026). Reads only the 20 m SCL COGs via a WarpedVRT (nearest); light on memory.
Usage: scl_only.py --shelf Nivlisen  (all dates that have <date>.json but no _scl.tif)"""
import argparse, glob, json, os, sys
import numpy as np, rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import stac, shelves, preprocess
ap = argparse.ArgumentParser(); ap.add_argument("--shelf", default="Nivlisen"); a = ap.parse_args()
dtr, shape, dcrs, aoi, _ = shelves.grid(a.shelf)
sdir = shelves.SHELVES[a.shelf]["out"]
for jf in sorted(glob.glob(os.path.join(sdir, "20??-??", "20??-??-??.json"))):
    d = os.path.basename(jf)[:10]; outp = jf.replace(".json", "_scl.tif")
    if os.path.exists(outp): continue
    rec = json.load(open(jf)); scl = np.zeros(shape, "uint8")
    with rasterio.open(jf.replace(".json", "_lakes090.tif")) as s: valid = s.read(1) != 255
    for t in rec["tiles"]:
        it = stac.es_item(t["item"])
        with rasterio.Env(**preprocess.GDAL_ENV), rasterio.open(it["assets"]["scl"]["href"]) as ds, \
             WarpedVRT(ds, crs=dcrs, transform=dtr, width=shape[1], height=shape[0], resampling=Resampling.nearest,
                       nodata=0) as v:
            x = v.read(1); m = (scl == 0) & (x > 0); scl[m] = x[m]; del x
    scl[~valid] = 0
    with rasterio.open(outp, "w", driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="uint8", crs=dcrs,
                       transform=dtr, compress="deflate", tiled=True, nodata=0) as o:
        o.write(scl, 1)
    print(d, "SCL classes (km2):", {int(k): round(int(c) * 1e-4, 1) for k, c in zip(*np.unique(scl[valid], return_counts=True))}, flush=True)
