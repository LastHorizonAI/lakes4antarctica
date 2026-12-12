"""Compare our 2023/24 season union (p>0.9, 2 dates) with DLR PolarLakes sum_2023-11-01_2024-03-31 (>0 = water in any
period) inside each shelf AOI. PROVISIONAL: different date sets (PL uses ~10 half-month periods, we use 2 dates)."""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, rasterio
from rasterio.windows import from_bounds
from l4a.shelves import SHELVES, grid
out = {}
for s in ["Riiser", "Baudouin-W", "Baudouin-E"]:
    tr, shape, crs, aoi, _ = grid(s)
    f = os.path.join(SHELVES[s]["out"], "2023-24", "season_max_lakes090.tif")
    if not os.path.exists(f): continue
    with rasterio.open(f) as d:
        assert d.transform == tr and d.shape == shape
        ours = (d.read(1) == 1) & aoi
    with rasterio.open(SHELVES[s]["ref"]) as d:
        w = from_bounds(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f, transform=d.transform)
        w = rasterio.windows.Window(round(w.col_off), round(w.row_off), shape[1], shape[0])
        pl = d.read(1, window=w, boundless=True, fill_value=0)
        pl = (pl > 0) & (pl != (d.nodata if d.nodata is not None else -9999)) & aoi
    inter = (ours & pl).sum(); uni = (ours | pl).sum()
    out[s] = dict(ours_km2=round(ours.sum() / 1e4, 3), polarlakes_sum_km2=round(pl.sum() / 1e4, 3),
                  iou=round(inter / uni, 3) if uni else None,
                  frac_ours_in_pl=round(inter / ours.sum(), 3) if ours.sum() else None,
                  frac_pl_in_ours=round(inter / pl.sum(), 3) if pl.sum() else None)
    print(s, out[s], flush=True)
json.dump(out, open("maps/compare_polarlakes_2023-24_shelves.json", "w"), indent=1)
