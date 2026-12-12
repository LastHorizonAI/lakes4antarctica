"""Score other PUBLIC lake detectors on the same test sets as DLR's model (pre-declared settings, nothing tuned on test):
rules (Moussavi 2020, Corr 2022 Dual-NDWI, Stokes 2019 NDWI_GNIR>0.30, NDWI_ice>0.25) and the Chudley et al. 2026
Greenland U-Net (p>0.5). Output mirrors run_testset.py: <out>/<method>/per_site.jsonl with counts under the same key
"thr0.9_oceanTrue" (= each method's own decision rule + nodata/ocean exclusion, scored on the DLR label grid), and
<out>/points_<method>.json {"prob": {pid: 0/1}} at the crop centre for the label points.
Usage: python scripts/public_baselines.py --bands runs/2026-11-28_r2/bands --out runs/2026-11-28_r2/baselines --stage test|points"""
import argparse, glob, json, os, sys, time
import numpy as np, rasterio
from rasterio.warp import Resampling
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, masks, metrics, physics, chudley  # noqa
from run_testset import LAB, to_grid, PAPER_SITES  # noqa
METHODS = list(physics.RULES) + ["chudley2026"]


def decide(B, baseline, m, mdl):
    if m == "chudley2026":
        p = chudley.predict(mdl, chudley.chudley_input(B, baseline)); return p > 0.5, p
    return physics.RULES[m](B), None


def stage_test(bands, out, methods):
    mdl = chudley.load() if "chudley2026" in methods else None
    labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
    for f in sorted(glob.glob(os.path.join(bands, "test", "*.npz"))):
        s = os.path.basename(f)[:-4]; z = np.load(f); B = z["bands"].astype("float32"); nod = z["nod"]
        tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"]))
        with rasterio.open(labf[s]) as L: lab = L.read(1); ltr = L.transform; lcrs = L.crs
        ocean = masks.ocean_buffer(nod.shape, tr, crs)
        for m in methods:
            od = os.path.join(out, m); os.makedirs(od, exist_ok=True); resf = os.path.join(od, "per_site.jsonl")
            done = {json.loads(l)["site"] for l in open(resf)} if os.path.exists(resf) else set()
            if s in done: continue
            t0 = time.time(); rec = dict(site=s, method=m, in_paper_test_set=s in PAPER_SITES, baseline=float(z["baseline"]))
            c, p = decide(B, float(z["baseline"]), m, mdl); rec["counts"] = {}
            for use_ocean in (False, True):
                cc = c.copy(); cc[nod | ocean if use_ocean else nod] = False
                g = to_grid(cc.astype("uint8"), tr, crs, lab.shape, ltr, lcrs)
                rec["counts"][f"thr0.9_ocean{use_ocean}"] = metrics.confusion(g == 1, lab)
            if p is not None:
                np.savez_compressed(os.path.join(od, f"{s}_prob.npz"), prob_on_label_grid=to_grid(p, tr, crs, lab.shape, ltr, lcrs, Resampling.bilinear).astype("float16"))
            rec["f1_ocean"] = round(metrics.scores(rec["counts"]["thr0.9_oceanTrue"])["f1"], 4); rec["sec"] = round(time.time() - t0, 1)
            open(resf, "a").write(json.dumps(rec) + "\n"); print(s, m, rec["f1_ocean"], rec["sec"], flush=True)


def stage_points(bands, out, methods):
    mdl = chudley.load() if "chudley2026" in methods else None
    res = {m: {} for m in methods}; extra = {"chudley2026_p": {}, "ndwi_ice": {}}
    for f in sorted(glob.glob(os.path.join(bands, "points", "*.npz"))):
        pid = os.path.basename(f)[:-4]; z = np.load(f); B = z["bands"].astype("float32")
        for m in methods:
            c, p = decide(B, float(z["baseline"]), m, mdl); res[m][pid] = float(c[240, 240])
            if p is not None:
                extra["chudley2026_p"][pid] = round(float(p[240, 240]), 4)
                os.makedirs(os.path.join(out, "chudley_crops"), exist_ok=True)
                np.savez_compressed(os.path.join(out, "chudley_crops", pid + ".npz"), prob=p.astype("float16"))
        extra["ndwi_ice"][pid] = round(float(physics.ndwi_ice(B)[240, 240]), 4)
    for m in methods:
        json.dump({"method": m, "prob": res[m], "note": "0/1 decision of the method's own rule at the crop centre"}, open(os.path.join(out, f"points_{m}.json"), "w"))
    json.dump(extra, open(os.path.join(out, "points_extra.json"), "w")); print({m: sum(v.values()) for m, v in res.items()}, len(res[methods[0]]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bands", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True); ap.add_argument("--methods", default=",".join(METHODS)); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"test": stage_test, "points": stage_points}[a.stage](a.bands, a.out, a.methods.split(","))
