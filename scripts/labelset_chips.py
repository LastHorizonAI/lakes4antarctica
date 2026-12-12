"""Fetch 10 m RGB chips (B04/B03/B02 reflectance, correct BOA offset) around label points from Earth Search COGs.
Usage: labelset_chips.py <points.csv> <out.npz> [--half 48]
Points need: pid, aoi (or shelf), date, x3031, y3031. Items come from our map JSON for that date; for dates we did
not map (some reviewer A dates) from ../internal-work/step2_selected.json, with the offset decided from B11 in a window."""
import argparse, csv, json, os, sys, glob
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
from rasterio.windows import Window
from shapely.geometry import shape, Point
from shapely.ops import transform as stransform
import pyproj
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, stac, shelves, preprocess
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); ap.add_argument("--half", type=int, default=48)
a = ap.parse_args(); H = a.half
pts = list(csv.DictReader(open(a.csv)))
done = dict(np.load(a.out)) if os.path.exists(a.out) else {}
to3031 = pyproj.Transformer.from_crs(4326, 3031, always_xy=True).transform
pol_sel = {r["date"]: r["ids"] for r in json.load(open(os.path.join(ROOT, "..", "internal-work", "step2_selected.json")))}
def items_for(aoi, d):
    sd = shelves.SHELVES[aoi]["out"]
    js = glob.glob(os.path.join(sd, "20??-??", f"{d}.json"))
    if js:
        return [(t["item"], t["offsets"][0] if len(t["offsets"]) == 1 else None) for t in json.load(open(js[0]))["tiles"]]
    return [(i, None) for i in pol_sel.get(d, [])]
groups = {}
for p in pts:
    if p["pid"] in done: continue
    groups.setdefault((p.get("aoi") or p["shelf"], p["date"]), []).append(p)
n = 0
with rasterio.Env(**preprocess.GDAL_ENV):
    for (aoi, d), ps in sorted(groups.items()):
        cand = []
        for iid, off in items_for(aoi, d):
            it = stac.es_item(iid); cand.append((it, off, stac_shape := stransform(to3031, shape(it["geometry"]))))
        opened = {}
        for p in ps:
            x, y = float(p["x3031"]), float(p["y3031"])
            for it, off, g in cand:
                if not g.buffer(-H * 10).contains(Point(x, y)): continue
                k = it["id"]
                if k not in opened:
                    opened[k] = {b: rasterio.open(it["assets"][b]["href"]) for b in ("red", "green", "blue", "swir16")}
                ds = opened[k]; crs = ds["green"].crs
                (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y])
                r, c = ds["green"].index(ux, uy)
                arr = np.stack([ds[b].read(1, window=Window(c - H, r - H, 2 * H, 2 * H), boundless=True, fill_value=0)
                                for b in ("red", "green", "blue")]).astype("float32")
                if (arr[:, H, H] == 0).any(): continue
                if off is None:
                    sw = ds["swir16"].read(1, window=Window(c // 2 - H, r // 2 - H, 2 * H, 2 * H), boundless=True, fill_value=0)
                    off = stac.decide_offset(it, sw)[0]
                rgb = np.where(arr == 0, np.nan, arr * 1e-4 + off).astype("float16")
                done[p["pid"]] = rgb; n += 1
                break
            else:
                print("no chip", p["pid"], aoi, d, flush=True)
        for v in opened.values():
            for s in v.values(): s.close()
        np.savez_compressed(a.out, **done)
        print(aoi, d, len(ps), "points; total chips", len(done), flush=True)
print("new chips", n, "total", len(done))
