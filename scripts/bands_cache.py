"""Round-2 band cache ($0, no accounts, resumable): the six L2A reflectance bands [B02,B03,B04,B08,B11,B12] (float16,
offset via decide_offset) on exactly the grids of the Step 3 feature cache, so physics rules / other public models can
be scored on the same pixels as DLR's model.
  test   : 17 DLR test sites (same item + window as runs/2026-11-28_ft/cache/test; B03 checked against the cached feature)
  points : 886 label points, 480x480 crop on the same item as cache/points (item from points_log.jsonl)
Usage: python scripts/bands_cache.py --ft-cache runs/2026-11-28_ft/cache --out runs/2026-11-28_r2/bands --stage test|points"""
import argparse, json, os, sys, time
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess  # noqa
from l4a.local import safe_item  # noqa
from run_testset import test_rows, find_item, LAB  # noqa
from ft_cache import crop_at  # noqa
import glob
SAFE = "data/l2a_local/S2A_MSIL2A_20170104T054712_N9999_R019_T39DVF_20261128T063536.SAFE"
LOCAL = {s: SAFE for s in ("Enderby-1-1", "Enderby-1-2", "Enderby-1-3")}


def stack(refl): return np.stack([refl[k] for k in stac.BANDS], -1)


def stage_test(fc, out):
    D = os.path.join(out, "test"); os.makedirs(D, exist_ok=True); log = open(os.path.join(out, "test_log.jsonl"), "a")
    labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
    for r in test_rows():
        s = r["site"]; f = os.path.join(D, s + ".npz")
        if os.path.exists(f): continue
        t0 = time.time(); rec = dict(site=s)
        try:
            z = np.load(os.path.join(fc, "test", s + ".npz")); meta = json.loads(str(z["item"]))
            it = safe_item(os.path.join(ROOT, LOCAL[s])) if s in LOCAL else stac.es_item(meta["id"]) if meta["_source"].startswith("earth") else find_item(r["scene_id"])
            with rasterio.open(labf[s]) as L: lb = tuple(L.bounds)
            dn, tr, crs = preprocess.read_dn(it, lb, "EPSG:3031", 480)
            refl, off, why = preprocess.to_reflectance(dn, it); b = stack(refl); del dn, refl
            ok = b.shape[:2] == z["feat"].shape[:2] and np.allclose(np.nan_to_num(b[..., 1]), np.nan_to_num(z["feat"][..., 0]), atol=1e-4)
            if not ok: raise RuntimeError(f"grid/B03 mismatch vs feature cache {b.shape} {z['feat'].shape}")
            np.savez_compressed(f, bands=b.astype("float16"), nod=z["nod"], tr=z["tr"], crs=z["crs"], item=z["item"], off=off,
                                baseline=stac.baseline(it))
            rec.update(item=it["id"], off=off, baseline=stac.baseline(it), shape=list(b.shape))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1); log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)


def stage_points(fc, out):
    import csv
    D = os.path.join(out, "points"); os.makedirs(D, exist_ok=True); log = open(os.path.join(out, "points_log.jsonl"), "a")
    recs = {}
    for l in open(os.path.join(fc, "points_log.jsonl")):
        r = json.loads(l)
        if "item" in r: recs[r["pid"]] = r
    rows = {r["pid"]: r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv")))}
    items = {}
    for k, (pid, pr) in enumerate(sorted(recs.items())):
        f = os.path.join(D, pid + ".npz")
        if os.path.exists(f): continue
        t0 = time.time(); rec = dict(pid=pid)
        try:
            r = rows[pid]; x, y = float(r["x3031"]), float(r["y3031"])
            if pr["item"] not in items: items[pr["item"]] = stac.es_item(pr["item"])
            it = items[pr["item"]]
            dn, tr, crs = preprocess.read_dn(it, (x - 2600, y - 2600, x + 2600, y + 2600), "EPSG:3031", 0)
            (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
            refl, off, why = preprocess.to_reflectance(dn, it); b = crop_at(stack(refl), rr, cc); del dn, refl
            g = np.load(os.path.join(fc, "points", pid + ".npz"))["feat"][..., 0].astype("float32")
            d = np.nanmax(np.abs(b[..., 1] - g)) if np.isfinite(g).any() else 0.0
            if d > 2e-3: raise RuntimeError(f"B03 mismatch vs feature cache (max |d| {d})")
            np.savez_compressed(f, bands=b.astype("float16"), off=off, baseline=stac.baseline(it), date=it["properties"]["datetime"][:10])
            rec.update(item=pr["item"], off=off, maxdiff=round(float(d), 5))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1); log.write(json.dumps(rec) + "\n"); log.flush()
        if k % 25 == 0 or "error" in rec: print(k, rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ft-cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True); a = ap.parse_args()
    {"test": stage_test, "points": stage_points}[a.stage](a.ft_cache, a.out)
