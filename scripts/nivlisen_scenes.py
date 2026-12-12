"""List Sentinel-2 L2A acquisitions over the PolarLakes Nivlisen AOI per melt season and score each
(date, orbit) by AOI coverage and SCL cloud fraction inside the AOI (read at ~200 m from COG overviews).
Writes <shelf out>/scene_candidates.json (Nivlisen: maps/scene_candidates.json).
Usage: scene screening for another shelf: --shelf Riiser --peak (Dec 1 - Feb 28 only) --max-tile-cloud 60"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, stac, preprocess, shelves  # noqa

AOI = os.path.join(ROOT, "data", "aoi", "AOI_Nivlisen.shp")
SEASONS = {"2023-24": "2023-11-15T00:00:00Z/2024-03-15T23:59:59Z",
           "2024-25": "2024-11-15T00:00:00Z/2025-03-15T23:59:59Z",
           "2025-26": "2025-11-15T00:00:00Z/2026-03-15T23:59:59Z"}
RES = 200.0


PEAK = {"2023-24": "2023-12-01T00:00:00Z/2024-02-28T23:59:59Z",
        "2024-25": "2024-12-01T00:00:00Z/2025-02-28T23:59:59Z",
        "2025-26": "2025-12-01T00:00:00Z/2026-02-28T23:59:59Z"}


def aoi_grid(shelf="Nivlisen"):
    geom = shelves.aoi_geom(shelf)
    l, b, r, t = geom.bounds
    W, H = int(np.ceil((r - l) / RES)), int(np.ceil((t - b) / RES))
    tr = rasterio.transform.from_origin(l, t, RES, RES)
    m = rasterize([(geom, 1)], out_shape=(H, W), transform=tr, fill=0, dtype="uint8") == 1
    return geom, (l, b, r, t), tr, (H, W), m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shelf", default="Nivlisen")
    ap.add_argument("--peak", action="store_true"); ap.add_argument("--max-tile-cloud", type=float, default=101)
    a = ap.parse_args()
    g, bnds, tr, shape, aoim = aoi_grid(a.shelf)
    bbox = list(transform_bounds("EPSG:3031", "EPSG:4326", *bnds, densify_pts=21))
    out = {}
    for season, dt in (PEAK if a.peak else SEASONS).items():
        items = [i for i in stac.es_search(bbox, dt) if i["properties"].get("eo:cloud_cover", 0) <= a.max_tile_cloud]
        groups = defaultdict(list)
        for it in items:
            p = it["properties"]
            groups[(p["datetime"][:10], p.get("sat:relative_orbit"), it["id"][:3])].append(it)
        rows = []
        for (d, orb, sat), its in sorted(groups.items()):
            valid = np.zeros(shape, bool); cloud = np.zeros(shape, bool); shadow = np.zeros(shape, bool)
            for it in its:
                with rasterio.Env(**preprocess.GDAL_ENV), rasterio.open(it["assets"]["scl"]["href"]) as ds:
                    dst = np.zeros(shape, "uint8")
                    rasterio.warp.reproject(rasterio.band(ds, 1), dst, src_transform=ds.transform, src_crs=ds.crs,
                                            dst_transform=tr, dst_crs="EPSG:3031",
                                            resampling=rasterio.enums.Resampling.nearest, src_nodata=0, dst_nodata=0)
                v = dst > 0
                valid |= v
                cloud |= np.isin(dst, [8, 9, 10]) & v
                shadow |= (dst == 3) & v
            cov = float((valid & aoim).sum() / aoim.sum())
            cl = float((cloud & aoim).sum() / max((valid & aoim).sum(), 1))
            rows.append(dict(date=d, orbit=orb, sat=sat, items=[i["id"] for i in its],
                             tile_cloud=[round(i["properties"].get("eo:cloud_cover", -1), 1) for i in its],
                             aoi_coverage=round(cov, 3), aoi_scl_cloud_frac=round(cl, 3),
                             aoi_scl_shadow_frac=round(float((shadow & aoim).sum() / max((valid & aoim).sum(), 1)), 3),
                             baselines=[i["properties"].get("s2:processing_baseline") for i in its]))
            print(season, rows[-1], flush=True)
        out[season] = rows
    od = shelves.SHELVES[a.shelf]["out"]; os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "scene_candidates.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
