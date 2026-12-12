"""Run DLR's released S2 U-Net on the published Lakes4Antarctica test sites and score it.

Usage: envs/venv/bin/python scripts/run_testset.py --run runs/2026-11-27_baseline_testset [--sites A,B]
       [--local-safe SITE=/path/to/L2A.SAFE ...]
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
import openpyxl
import rasterio
from rasterio.warp import reproject, Resampling

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, WEIGHTS, stac, preprocess, model, masks, metrics  # noqa: E402
from l4a.local import safe_item  # noqa: E402

LAB = os.path.join(ROOT, "data", "labels", "SGL-S2-train-test-data")
PAPER_SITES = ["Abbott-1-1", "Enderby-1-1", "Enderby-1-2", "Enderby-1-3", "GeorgeVI-7-1", "Hull-1-1", "Hull-1-2",
               "LarsenC-1-1", "LarsenC-1-2", "Moscow-1-1", "Moscow-1-2", "Nivlisen-1-1", "Nivlisen-1-2",
               "Roi-1-1", "Roi-1-2", "Roi-1-3"]   # 16 sites in Koehler et al. 2026 Fig. 6 ("Abbot-1-1" there)


def test_rows():
    wb = openpyxl.load_workbook(os.path.join(LAB, "Train-Test-Data-Sentinel-2-IDs.xlsx"), read_only=True)
    rows = [r for r in list(wb["Testing"].iter_rows(values_only=True))[1:] if r[0]]
    return [dict(region=r[0], scene=r[1], site=r[2], date=str(r[3])[:10], description=r[5], scene_id=r[6]) for r in rows]


def find_item(scene_id):
    sat = scene_id[:3]
    tile = scene_id.split("_")[5][1:]
    d = scene_id.split("_")[2][:8]
    for v in ["0", "1"]:
        try:
            return stac.es_item(f"{sat}_{tile}_{d}_{v}_L2A")
        except Exception:
            pass
    return stac.pc_item(tile, f"{d[:4]}-{d[4:6]}-{d[6:]}")


def to_grid(arr, tr, crs, shape, dtr, dcrs, res=Resampling.nearest):
    out = np.zeros(shape, arr.dtype)
    reproject(arr, out, src_transform=tr, src_crs=crs, dst_transform=dtr, dst_crs=dcrs, resampling=res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sites")
    ap.add_argument("--margin", type=int, default=480)
    ap.add_argument("--local-safe", nargs="*", default=[])
    ap.add_argument("--weights", default=WEIGHTS, help="Keras .h5 weights (default: DLR released model A)")
    ap.add_argument("--feat-cache", help="dir: load per-site features from here if present, else fetch and save (float32)")
    a = ap.parse_args()
    mdl = model.load(a.weights)
    os.makedirs(a.run, exist_ok=True)
    local = dict(s.split("=", 1) for s in a.local_safe)
    only = a.sites.split(",") if a.sites else None
    rows = test_rows()
    labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
    cache = {}
    resf = os.path.join(a.run, "per_site.jsonl")
    for r in rows:
        site = r["site"]
        if only and site not in only:
            continue
        t0 = time.time()
        rec = dict(r, in_paper_test_set=site in PAPER_SITES)
        try:
            with rasterio.open(labf[site]) as L:
                lab = L.read(1); ltr = L.transform; lcrs = L.crs; lb = L.bounds
            fc = os.path.join(a.feat_cache, f"{site}.npz") if a.feat_cache else None
            if fc and os.path.exists(fc):
                z = np.load(fc, allow_pickle=False)
                feat = z["feat"]; nod = z["nod"]; tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"]))
                it = json.loads(str(z["item"])); off = float(z["off"]); why = str(z["why"])
            else:
                key = r["scene_id"]
                if key not in cache:
                    cache[key] = safe_item(local[site]) if site in local else find_item(key)
                it = cache[key]
                if it is None:
                    raise RuntimeError("no account-free L2A item found (Earth Search, Planetary Computer)")
                dn, tr, crs = preprocess.read_dn(it, tuple(lb), "EPSG:3031", a.margin)
                refl, off, why = preprocess.to_reflectance(dn, it)
                del dn
                nod = np.isnan(refl["green"])
                feat = preprocess.features(refl)
                del refl
                if fc:
                    os.makedirs(a.feat_cache, exist_ok=True)
                    meta = dict(id=it["id"], _source=it["_source"], properties={k: it["properties"].get(k) for k in
                                ("s2:processing_baseline", "s2:product_uri")})
                    np.savez_compressed(fc, feat=feat.astype("float32"), nod=nod, tr=np.array(tuple(tr)[:6]), crs=str(crs),
                                        item=json.dumps(meta), off=off, why=why)
            prob, ntiles = model.predict_prob(feat, mdl=mdl)
            rec["weights"] = os.path.relpath(a.weights, ROOT)
            ocean = masks.ocean_buffer(prob.shape, tr, crs)
            rec.update(item_id=it["id"], item_source=it["_source"], item_baseline=it["properties"].get("s2:processing_baseline"),
                       product_uri=it["properties"].get("s2:product_uri"), offset=off, offset_reason=why,
                       window_px=list(prob.shape), tiles=ntiles, ocean_frac_in_window=float(ocean.mean()))
            pr_lab = to_grid(prob, tr, crs, lab.shape, ltr, lcrs, Resampling.bilinear)
            np.savez_compressed(os.path.join(a.run, f"{site}_prob.npz"), prob_on_label_grid=pr_lab.astype("float16"))
            rec["counts"] = {}
            for thr in (0.9, 0.99):
                for use_ocean in (False, True):
                    excl = nod | ocean if use_ocean else nod
                    c = masks.classify(prob, thr, excl)
                    p = to_grid(c, tr, crs, lab.shape, ltr, lcrs)
                    rec["counts"][f"thr{thr}_ocean{use_ocean}"] = metrics.confusion(p == 1, lab)
                    if thr == 0.9 and not use_ocean:
                        prof = dict(driver="GTiff", height=lab.shape[0], width=lab.shape[1], count=1, dtype="uint8",
                                    crs=lcrs, transform=ltr, compress="deflate", nodata=255)
                        with rasterio.open(os.path.join(a.run, f"{site}_pred090.tif"), "w", **prof) as o:
                            o.write(p.astype("uint8"), 1)
            c = rec["counts"]["thr0.9_oceanFalse"]
            rec["f1_090_noocean"] = round(metrics.scores(c)["f1"], 4)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1)
        print(json.dumps({k: v for k, v in rec.items() if k != "counts"}), flush=True)
        with open(resf, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
