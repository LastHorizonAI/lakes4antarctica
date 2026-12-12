"""TerraMind feasibility (Part 2) training chips, $0 and resumable: 480x480 crops of 6 L2A bands [B02,B03,B04,B08,B11,B12]
(float16 reflectance, offset via decide_offset) + the DLR label (0/1, 255 = outside label) from DLR's own TRAINING tiles
(Zenodo 15723722 train/). Excluded: tiles on the unseen shelf (Riiser), on Nivlisen / Roi Baudouin (held-out-block shelves),
and any tile whose footprint touches a DLR TEST label footprint. 4 crops per tile (2 centred on random lake pixels, 2 random;
seed 0), as scripts/ft_cache.py stage_replay.  Usage: python scripts/tm_chips.py --out data/cache/tm_replay"""
import argparse, glob, json, os, sys
import numpy as np, rasterio, openpyxl
from rasterio.warp import transform as wtransform, transform_bounds, reproject, Resampling
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess  # noqa
from run_testset import find_item, LAB  # noqa
from ft_cache import crop_at  # noqa
EXCL = ("Riiser", "Nivlisen", "Roi")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--per-tile", type=int, default=4); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); log = open(os.path.join(a.out, "log.jsonl"), "a")
wb = openpyxl.load_workbook(os.path.join(LAB, "Train-Test-Data-Sentinel-2-IDs.xlsx"), read_only=True)
sid = {r[2]: r[6] for r in list(wb["Training"].iter_rows(values_only=True))[1:] if r[0]}
test_fp = []
for f in glob.glob(f"{LAB}/test/*.tif"):
    with rasterio.open(f) as s: test_fp.append(transform_bounds(s.crs, "EPSG:3031", *s.bounds))
rng = np.random.default_rng(0)
for f in sorted(glob.glob(f"{LAB}/train/*.tif")):
    name = os.path.basename(f).split("_")[0]; rec = dict(tile=name)
    with rasterio.open(f) as s: lab = s.read(1); ltr = s.transform; lcrs = s.crs; b = transform_bounds(s.crs, "EPSG:3031", *s.bounds)
    lk = np.argwhere(lab == 1); cen = []
    for j in range(a.per_tile):   # centres drawn for every tile in fixed order, so the choice does not depend on what is skipped
        cen.append(tuple(lk[rng.integers(len(lk))]) if (j < a.per_tile // 2 and len(lk)) else (int(rng.integers(lab.shape[0])), int(rng.integers(lab.shape[1]))))
    try:
        if name.startswith(EXCL): rec["skipped"] = "excluded shelf (unseen / held-out-block shelves)"; continue
        if any(not (b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3]) for t in test_fp): rec["skipped"] = "touches a DLR test footprint"; continue
        if all(os.path.exists(os.path.join(a.out, f"{name}_{j}.npz")) for j in range(a.per_tile)): rec["skipped"] = "done"; continue
        it = find_item(sid[name]); rec["item"] = it["id"] if it else None
        if it is None: rec["skipped"] = "no account-free L2A item"; continue
        for j, (r, c) in enumerate(cen):
            fo = os.path.join(a.out, f"{name}_{j}.npz")
            if os.path.exists(fo): continue
            cx, cy = rasterio.transform.xy(ltr, r, c)
            dn, tr, crs = preprocess.read_dn(it, (cx - 2600, cy - 2600, cx + 2600, cy + 2600), lcrs.to_string(), 0)
            refl, off, why = preprocess.to_reflectance(dn, it); B = np.stack([refl[k] for k in stac.BANDS], -1); del dn, refl
            L = np.full(B.shape[:2], 255, "uint8")
            reproject(lab.astype("uint8"), L, src_transform=ltr, src_crs=lcrs, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest, src_nodata=None, dst_nodata=255)
            (ux,), (uy,) = wtransform(lcrs, crs, [cx], [cy]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
            bc = crop_at(B, rr, cc); lc = crop_at(L[..., None].astype("float32"), rr, cc)[..., 0]
            lc = np.where(np.isnan(lc), 255, lc).astype("uint8"); lc[np.isnan(bc[..., 0])] = 255
            np.savez_compressed(fo, bands=bc.astype("float16"), label=lc, off=off)
            rec.setdefault("crops", []).append(dict(j=j, lake_frac=round(float((lc == 1).mean()), 4), labelled=round(float((lc != 255).mean()), 4)))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
