"""Compare our 2023/24 single-date Nivlisen maps with DLR PolarLakes bi-weekly maximum-extent rasters
(same 10 m EPSG:3031 grid). PolarLakes bi-weekly = max over all S1 + S2 scenes in the 2-week period."""
import json, os, sys
import numpy as np, rasterio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT  # noqa
PAIRS = {"2023-12-29": "bw_2023-12-16.tif", "2024-01-12": "bw_2024-01-01.tif",
         "2024-01-22": "bw_2024-01-16.tif", "2024-02-27": "bw_2024-02-16.tif"}
PL_STATS = {r.split(",")[0]: r.split(",") for r in open(os.path.join(ROOT, "data", "polarlakes_ref", "stats.csv")).read().splitlines()[1:]}
out = {}
for d, f in PAIRS.items():
    ours_f = os.path.join(ROOT, "maps", "2023-24", f"{d}_lakes090.tif")
    if not os.path.exists(ours_f):
        continue
    with rasterio.open(ours_f) as o, rasterio.open(os.path.join(ROOT, "data", "polarlakes_ref", f)) as p:
        assert o.transform == p.transform and o.shape == p.shape
        a = o.read(1); b = p.read(1) == 1
    v = a != 255
    ours = (a == 1) & v; pl = b & v
    inter = (ours & pl).sum(); uni = (ours | pl).sum()
    pdate = f[3:13]
    pl_period = "2023-12-15" if pdate == "2023-12-16" else ("2024-02-15" if pdate == "2024-02-16" else pdate)
    srow = PL_STATS.get(pl_period)
    out[d] = dict(polarlakes_file=f, ours_km2=round(ours.sum() * 1e-4, 3), polarlakes_km2_in_our_valid=round(pl.sum() * 1e-4, 3),
                  polarlakes_km2_whole_raster=round(b.sum() * 1e-4, 3),
                  polarlakes_stats_csv_max_area_km2=float(srow[5]) if srow and srow[5] else None,
                  polarlakes_s2_scene_count=float(srow[7]) if srow and srow[7] else None,
                  intersection_km2=round(inter * 1e-4, 3), iou=round(inter / uni, 3) if uni else None,
                  frac_of_ours_in_polarlakes=round(inter / ours.sum(), 3) if ours.sum() else None,
                  frac_of_polarlakes_in_ours=round(inter / pl.sum(), 3) if pl.sum() else None)
    print(d, out[d])
json.dump(out, open(os.path.join(ROOT, "maps", "2023-24", "polarlakes_comparison.json"), "w"), indent=1)
