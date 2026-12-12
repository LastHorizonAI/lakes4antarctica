"""Step 3 fine-tune input cache (fetch once, $0, no accounts). Resumable: skips files that exist.

  points : one 480x480 feature crop (float16, raw [B03,B04,SWI,AWEI]) centred on every label point in train / val /
           heldout blocks of labels/labelset_v2.csv, on the native 10 m grid of the first map tile that has data at the
           point (same tile order as the maps), + released-model (A) probability on that crop (teacher, float16).
  replay : DLR's own training tiles (data/labels/SGL-S2-train-test-data/train, Zenodo 15723721), 4 crops of 480 each
           (2 centred on random lake pixels, 2 random; seed 0), label reprojected (nearest) to the feature grid,
           255 = no label. Tiles whose footprint touches a DLR *test* label footprint are skipped.
Usage: python scripts/ft_cache.py --out runs/.../cache --stage points|replay
"""
import argparse, csv, glob, json, os, sys, time
import numpy as np, rasterio
from rasterio.warp import transform as wtransform, transform_bounds, reproject, Resampling
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess, model  # noqa
from run_testset import find_item, LAB  # noqa
import openpyxl

C = 480; HALF = 240


def crop_at(feat_full, r, c):
    """480x480 crop with the point at (240, 240); outside the window -> NaN."""
    H, W = feat_full.shape[:2]
    out = np.full((C, C, feat_full.shape[2]), np.nan, "float32")
    r0, c0 = r - HALF, c - HALF
    a0, b0 = max(r0, 0), max(c0, 0); a1, b1 = min(r0 + C, H), min(c0 + C, W)
    if a1 > a0 and b1 > b0:
        out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = feat_full[a0:a1, b0:b1]
    return out


def map_items(r):
    p = (f"maps/{r['season']}/{r['date']}.json" if r["aoi"] == "Nivlisen" else f"maps/{r['aoi']}/{r['season']}/{r['date']}.json")
    p = os.path.join(ROOT, p)
    if os.path.exists(p):
        return [t["item"] for t in json.load(open(p))["tiles"]], "map"
    lon, lat = float(r["lon"]), float(r["lat"])
    its = stac.es_search([lon - .05, lat - .02, lon + .05, lat + .02], f"{r['date']}T00:00:00Z/{r['date']}T23:59:59Z")
    return sorted(it["id"] for it in its), "search"


def in_bbox(it, lon, lat):
    b = it.get("bbox")
    return b is None or (b[0] - .01 <= lon <= b[2] + .01 and b[1] - .01 <= lat <= b[3] + .01)


def stage_points(out):
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))) if r["split"] in ("train", "val", "heldout")]
    D = os.path.join(out, "points"); os.makedirs(D, exist_ok=True)
    mdl = model.load(); items = {}; log = open(os.path.join(out, "points_log.jsonl"), "a")
    for k, r in enumerate(rows):
        f = os.path.join(D, r["pid"] + ".npz")
        if os.path.exists(f): continue
        t0 = time.time(); rec = dict(pid=r["pid"])
        try:
            ids, how = map_items(r); x, y = float(r["x3031"]), float(r["y3031"]); lon, lat = float(r["lon"]), float(r["lat"])
            got = None
            for iid in ids:
                if iid not in items: items[iid] = stac.es_item(iid)
                it = items[iid]
                if not in_bbox(it, lon, lat): continue
                try:
                    dn, tr, crs = preprocess.read_dn(it, (x - 2600, y - 2600, x + 2600, y + 2600), "EPSG:3031", 0)
                except rasterio.errors.WindowError:   # crop box entirely outside this tile
                    continue
                (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y])
                rr, cc = rasterio.transform.rowcol(tr, ux, uy)
                if not (0 <= rr < dn["green"].shape[0] and 0 <= cc < dn["green"].shape[1]) or dn["green"][rr, cc] == 0:
                    continue
                refl, off, why = preprocess.to_reflectance(dn, it)
                feat = crop_at(preprocess.features(refl), rr, cc); got = (iid, off, why); break
            if got is None: raise RuntimeError(f"no tile with data at point ({how}: {len(ids)} items)")
            p = model.predict_prob(feat, mdl=mdl)[0]
            np.savez_compressed(f, feat=feat.astype("float16"), teacher=p.astype("float16"))
            rec.update(item=got[0], offset=got[1], items_from=how, A_center=round(float(p[HALF, HALF]), 4),
                       map_prob=r["our_prob"], nan_frac=round(float(np.isnan(feat[..., 0]).mean()), 4))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1); log.write(json.dumps(rec) + "\n"); log.flush()
        if k % 25 == 0: print(k, len(rows), rec, flush=True)


def stage_replay(out, per_tile=4, seed=0):
    wb = openpyxl.load_workbook(os.path.join(LAB, "Train-Test-Data-Sentinel-2-IDs.xlsx"), read_only=True)
    tr_rows = [r for r in list(wb["Training"].iter_rows(values_only=True))[1:] if r[0]]
    sid = {r[2]: r[6] for r in tr_rows}
    test_fp = []
    for f in glob.glob(f"{LAB}/test/*.tif"):
        with rasterio.open(f) as s: test_fp.append(transform_bounds(s.crs, "EPSG:3031", *s.bounds))
    D = os.path.join(out, "replay"); os.makedirs(D, exist_ok=True); log = open(os.path.join(out, "replay_log.jsonl"), "a")
    rng = np.random.default_rng(seed)
    for f in sorted(glob.glob(f"{LAB}/train/*.tif")):
        name = os.path.basename(f).split("_")[0]; rec = dict(tile=name)
        try:
            with rasterio.open(f) as s:
                lab = s.read(1); ltr = s.transform; lcrs = s.crs; b3031 = transform_bounds(s.crs, "EPSG:3031", *s.bounds)
            # crop centres chosen before any fetch (deterministic in tile order)
            lk = np.argwhere(lab == 1); cen = []
            for j in range(per_tile):
                if j < per_tile // 2 and len(lk): cen.append(tuple(lk[rng.integers(len(lk))]))
                else: cen.append((int(rng.integers(lab.shape[0])), int(rng.integers(lab.shape[1]))))
            if any(not (b3031[2] < t[0] or b3031[0] > t[2] or b3031[3] < t[1] or b3031[1] > t[3]) for t in test_fp):
                rec["skipped"] = "footprint touches a DLR test-site label footprint"; raise StopIteration
            if all(os.path.exists(os.path.join(D, f"{name}_{j}.npz")) for j in range(per_tile)): continue
            key = sid.get(name) or sid.get(name.replace("_", ""))
            if not key: rec["skipped"] = "no scene id in xlsx"; raise StopIteration
            it = find_item(key)
            if it is None: rec["skipped"] = "no account-free L2A item"; raise StopIteration
            rec["item"] = it["id"]
            for j, (r, c) in enumerate(cen):
                fo = os.path.join(D, f"{name}_{j}.npz")
                if os.path.exists(fo): continue
                cx, cy = rasterio.transform.xy(ltr, r, c)
                bb = (cx - 2600, cy - 2600, cx + 2600, cy + 2600)
                dn, tr, crs = preprocess.read_dn(it, bb, lcrs.to_string(), 0)
                refl, off, why = preprocess.to_reflectance(dn, it); feat = preprocess.features(refl); del dn, refl
                L = np.full(feat.shape[:2], 255, "uint8")
                reproject(lab.astype("uint8"), L, src_transform=ltr, src_crs=lcrs, dst_transform=tr, dst_crs=crs,
                          resampling=Resampling.nearest, src_nodata=None, dst_nodata=255)
                # label pixels outside the label raster stay 255 (reproject leaves dst nodata there)
                (ux,), (uy,) = wtransform(lcrs, crs, [cx], [cy]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
                fc = crop_at(feat, rr, cc); lc = crop_at(L[..., None].astype("float32"), rr, cc)[..., 0]
                lc = np.where(np.isnan(lc), 255, lc).astype("uint8"); lc[np.isnan(fc[..., 0])] = 255
                np.savez_compressed(fo, feat=fc.astype("float16"), label=lc)
                rec.setdefault("crops", []).append(dict(j=j, lake_frac=round(float((lc == 1).mean()), 4),
                                                       labelled_frac=round(float((lc != 255).mean()), 4), offset=off))
        except StopIteration:
            pass
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--stage", required=True)
    a = ap.parse_args()
    {"points": stage_points, "replay": stage_replay}[a.stage](a.out)
