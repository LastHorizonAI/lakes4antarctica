"""Map supraglacial lakes on Nivlisen for chosen Sentinel-2 acquisition dates with DLR's released U-Net.

Usage: envs/venv312/bin/python scripts/map_nivlisen.py [--shelf Riiser] --season 2023-24 --dates 2024-01-12,2024-01-22
Shelves (src/l4a/shelves.py): Nivlisen (default, outputs maps/<season>/), Riiser, Baudouin-W, Baudouin-E
(outputs maps/<shelf>/<season>/), each on a 10 m grid aligned with DLR PolarLakes rasters for that shelf.
Grid: the PolarLakes Nivlisen 10 m EPSG:3031 grid (6268 x 8986) so outputs overlay DLR's product.
Per date: <date>_lakes090.tif (0 = no lake, 1 = lake, 255 = no data or outside AOI), <date>_prob.tif
(uint8 = round(100 * p), 255 = no data), <date>_cloudscl.tif (1 = SCL cloud/cirrus 8-10), quick-look PNG,
and a JSON record. Season: union of the processed dates (maximum extent) + season.json.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from affine import Affine
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, stac, preprocess, model, masks, shelves  # noqa: E402
from shapely.geometry import shape as _shape
from shapely.ops import transform as _stransform
import pyproj

REF = os.path.join(ROOT, "data", "polarlakes_ref", "bw_2024-01-16.tif")
AOI = os.path.join(ROOT, "data", "aoi", "AOI_Nivlisen.shp")
PX_KM2 = 100 / 1e6


def rx():
    t = 0
    for l in open("/proc/net/dev").read().splitlines()[2:]:
        n, v = l.split(":")
        if n.strip() != "lo":
            t += int(v.split()[0])
    return t


def grid():
    with rasterio.open(REF) as d:
        tr, shape, crs = d.transform, d.shape, d.crs
    g = gpd.read_file(AOI).to_crs(crs)
    aoi = rasterize([(x, 1) for x in g.geometry], out_shape=shape, transform=tr, fill=0, dtype="uint8") == 1
    return tr, shape, crs, aoi, tuple(g.total_bounds)


def warp(arr, tr, crs, shape, dtr, dcrs, res=Resampling.nearest, nodata=None):
    out = np.zeros(shape, arr.dtype) if nodata is None else np.full(shape, nodata, arr.dtype)
    reproject(arr, out, src_transform=tr, src_crs=crs, dst_transform=dtr, dst_crs=dcrs, resampling=res,
              src_nodata=nodata, dst_nodata=nodata)
    return out


def write(path, arr, tr, crs, nodata=None):
    prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype.name, crs=crs,
                transform=tr, compress="deflate", tiled=True, nodata=nodata)
    with rasterio.open(path, "w", **prof) as o:
        o.write(arr, 1)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def quicklook(path, rgb, lake, valid, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = 8
    r = np.nan_to_num(rgb[: lake.shape[0] // s, : lake.shape[1] // s]).clip(0, 1)
    lk = lake[::s, ::s][: r.shape[0], : r.shape[1]]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5), dpi=110)
    ax[0].imshow(r); ax[0].set_title(f"{title}  true colour (B04/B03/B02), 80 m display")
    ov = r.copy(); ov[lk] = [1, 0, 0]; ov[~valid[::s, ::s][: r.shape[0], : r.shape[1]]] = [0.3, 0.3, 0.3]
    ax[1].imshow(ov); ax[1].set_title("U-net lakes (p > 0.9) in red; grey = no data / outside AOI")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", required=True)
    ap.add_argument("--dates", required=True)
    ap.add_argument("--margin", type=int, default=480)
    ap.add_argument("--no-ocean-mask", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute dates that already have outputs")
    ap.add_argument("--shelf", default="Nivlisen", choices=sorted(shelves.SHELVES))
    ap.add_argument("--block-px", type=int, default=2000, help="max block edge on the output grid (memory bound)")
    a = ap.parse_args()
    sdir = shelves.SHELVES[a.shelf]["out"]
    out = os.path.join(sdir, a.season)
    os.makedirs(out, exist_ok=True)
    cand = json.load(open(os.path.join(sdir, "scene_candidates.json")))[a.season]
    dtr, shape, dcrs, aoi, aoib = shelves.grid(a.shelf)
    geom = shelves.aoi_geom(a.shelf)
    to3031 = pyproj.Transformer.from_crs(4326, 3031, always_xy=True).transform
    season_lake = np.zeros(shape, bool); season_valid = np.zeros(shape, bool)
    records = []
    for d in a.dates.split(","):
        t0, rx0 = time.time(), rx()
        jf = os.path.join(out, f"{d}.json")
        if os.path.exists(jf) and os.path.exists(os.path.join(out, f"{d}_lakes090.tif")) and not a.force:
            rec = json.load(open(jf))
            with rasterio.open(os.path.join(out, f"{d}_lakes090.tif")) as src:
                l8 = src.read(1)
            records.append(rec); season_lake |= l8 == 1; season_valid |= l8 != 255
            print("reuse", d, rec["lake_km2"], flush=True)
            continue
        rows = [r for r in cand if r["date"] == d]
        if not rows:
            raise SystemExit(f"{d} not in scene_candidates.json")
        lake = np.zeros(shape, bool); valid = np.zeros(shape, bool); cloud = np.zeros(shape, bool)
        prob_g = np.full(shape, 255, "uint8")
        scl_g = np.zeros(shape, "uint8")   # ESA SCL class (0 = no data), first tile wins
        S = 8; cshape = (shape[0] // S, shape[1] // S); ctr = dtr * Affine.scale(S)
        rgb = np.full(cshape + (3,), np.nan, "float32")
        tiles_used = []
        # process the AOI in blocks of <= block_px (+480 px context margin) to bound memory (< ~4 GB)
        NR = max(1, int(np.ceil(shape[0] / a.block_px))); NC = max(1, int(np.ceil(shape[1] / a.block_px)))
        rb = np.linspace(0, shape[0], NR + 1).astype(int); cb = np.linspace(0, shape[1], NC + 1).astype(int)
        for iid in sorted(sum((r["items"] for r in rows), [])):
            it = stac.es_item(iid)
            if it.get("geometry") and not _stransform(to3031, _shape(it["geometry"])).intersects(geom):
                print(d, iid, "footprint outside AOI, skipped", flush=True)
                continue
            ntiles = 0; offs = set()
            for bi in range(NR):
                for bj in range(NC):
                    r0, r1, c0, c1 = rb[bi], rb[bi + 1], cb[bj], cb[bj + 1]
                    if not aoi[r0:r1, c0:c1].any():
                        continue
                    btr = dtr * Affine.translation(c0, r0); bshape = (r1 - r0, c1 - c0)
                    x0, y0 = btr * (0, 0); x1, y1 = btr * (bshape[1], bshape[0])
                    bb = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                    try:
                        dn, tr, crs = preprocess.read_dn(it, bb, "EPSG:3031", a.margin, extra=("scl",))
                    except Exception as e:  # block outside this tile
                        continue
                    if dn["green"].size == 0 or not (dn["green"] > 0).any():
                        continue
                    refl, off, why = preprocess.to_reflectance(dn, it)
                    offs.add((off, why))
                    nod = np.isnan(refl["green"])
                    v_t = warp((~nod).astype("uint8"), tr, crs, bshape, btr, dcrs) == 1
                    vsl = valid[r0:r1, c0:c1]
                    new = v_t & ~vsl          # first tile wins for prob/rgb display; lakes are unioned
                    cr0, cr1, cc0, cc1 = r0 // S, r1 // S, c0 // S, c1 // S
                    if cr1 > cr0 and cc1 > cc0:
                        ctr_b = dtr * Affine.translation(cc0 * S, cr0 * S) * Affine.scale(S)
                        for k, band in enumerate(["red", "green", "blue"]):
                            bw = warp(np.nan_to_num(refl[band], nan=-9).astype("float32"), tr, crs,
                                      (cr1 - cr0, cc1 - cc0), ctr_b, dcrs, res=Resampling.average, nodata=-9)
                            x = rgb[cr0:cr1, cc0:cc1, k]; m = np.isnan(x) & (bw != -9); x[m] = bw[m]
                    cl = np.isin(dn["scl"], [8, 9, 10]).astype("uint8")
                    sw = warp(dn["scl"].astype("uint8"), tr, crs, bshape, btr, dcrs)
                    ssl = scl_g[r0:r1, c0:c1]; ssl[new] = sw[new]; del sw
                    del dn
                    feat = preprocess.features(refl)
                    del refl
                    prob, nt = model.predict_prob(feat)
                    ntiles += nt
                    del feat
                    excl = nod.copy()
                    if not a.no_ocean_mask:
                        excl |= masks.ocean_buffer(prob.shape, tr, crs)
                    c = masks.classify(prob, 0.9, excl)
                    lake[r0:r1, c0:c1] |= (warp(c, tr, crs, bshape, btr, dcrs) == 1) & v_t
                    cloud[r0:r1, c0:c1] |= (warp(cl, tr, crs, bshape, btr, dcrs) == 1) & v_t
                    p8 = np.where(nod, 255, np.round(prob * 100)).astype("uint8")
                    del prob
                    pw = warp(p8, tr, crs, bshape, btr, dcrs, nodata=255)
                    psl = prob_g[r0:r1, c0:c1]; psl[new] = pw[new]
                    vsl |= v_t
            if ntiles:
                tiles_used.append(dict(item=iid, product_uri=it["properties"].get("s2:product_uri"),
                                       baseline=it["properties"].get("s2:processing_baseline"),
                                       tile_cloud_cover=it["properties"].get("eo:cloud_cover"),
                                       offsets=sorted({o for o, _ in offs}), offset_reasons=sorted({w for _, w in offs}),
                                       unet_tiles=ntiles))
            print(d, iid, ntiles, "tiles", round(time.time() - t0), "s", flush=True)
        valid &= aoi
        lake &= valid
        cloud &= valid
        lab = np.where(valid, lake.astype("uint8"), 255).astype("uint8")
        prob_g[~valid] = 255
        sha = {f"{d}_lakes090.tif": write(os.path.join(out, f"{d}_lakes090.tif"), lab, dtr, dcrs, 255),
               f"{d}_prob.tif": write(os.path.join(out, f"{d}_prob.tif"), prob_g, dtr, dcrs, 255),
               f"{d}_scl.tif": write(os.path.join(out, f"{d}_scl.tif"), np.where(valid, scl_g, 0).astype("uint8"),
                                     dtr, dcrs, 0),
               f"{d}_cloudscl.tif": write(os.path.join(out, f"{d}_cloudscl.tif"),
                                          np.where(valid, cloud.astype("uint8"), 255).astype("uint8"), dtr, dcrs, 255)}
        quicklook(os.path.join(out, f"{d}_quicklook.png"), rgb, lake, valid, f"{a.shelf} {d}")
        rec = dict(shelf=a.shelf, provisional=True, date=d, season=a.season, tiles=tiles_used, aoi_km2=round(aoi.sum() * PX_KM2, 2),
                   valid_km2=round(valid.sum() * PX_KM2, 2), valid_frac_of_aoi=round(valid.sum() / aoi.sum(), 4),
                   scl_cloud_frac_of_valid=round(cloud.sum() / max(valid.sum(), 1), 4),
                   lake_km2=round(lake.sum() * PX_KM2, 3),
                   lake_km2_in_scl_cloud=round((lake & cloud).sum() * PX_KM2, 3),
                   threshold=0.9, ocean_mask=not a.no_ocean_mask, dem_mask=False,
                   download_MB=round((rx() - rx0) / 1e6, 1), sec=round(time.time() - t0), sha256=sha)
        records.append(rec)
        json.dump(rec, open(os.path.join(out, f"{d}.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in rec.items() if k not in ("tiles", "sha256")}), flush=True)
        season_lake |= lake; season_valid |= valid
    smax = np.where(season_valid, season_lake.astype("uint8"), 255).astype("uint8")
    sha = write(os.path.join(out, "season_max_lakes090.tif"), smax, dtr, dcrs, 255)
    best = max(records, key=lambda r: r["lake_km2"])
    summ = dict(shelf=a.shelf, provisional=True, season=a.season, dates=[r["date"] for r in records],
                per_date_lake_km2={r["date"]: r["lake_km2"] for r in records},
                per_date_valid_frac={r["date"]: r["valid_frac_of_aoi"] for r in records},
                per_date_scl_cloud_frac={r["date"]: r["scl_cloud_frac_of_valid"] for r in records},
                max_single_date_lake_km2=best["lake_km2"], max_single_date=best["date"],
                union_max_extent_lake_km2=round(season_lake.sum() * PX_KM2, 3),
                union_valid_frac_of_aoi=round(season_valid.sum() / aoi.sum(), 4),
                aoi=f"DLR PolarLakes AOI ({shelves.SHELVES[a.shelf]['aoi'].split('/')[-1]}, clip {shelves.SHELVES[a.shelf]['clip']}), "
                    f"{aoi.sum() * PX_KM2:.1f} km2", sha256_season_max=sha)
    json.dump(summ, open(os.path.join(out, "season.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
