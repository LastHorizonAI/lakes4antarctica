"""Round-3 test-site evaluation of ALL arms in one pass (same decision rule as run_testset: p>thr, 3-px sieve, nodata+coastline exclusion):
arms (pre-declared): A (DLR released), s0,s1,s2 (round-3 seeds), ens3 = mean of the 3 seeds, dlrens = 0.5*A + 0.5*ens3.
Thresholds 0.5,0.7,0.8,0.9,0.95,0.99 are all computed here; WHICH threshold an arm uses is decided elsewhere (0.9 = pre-registered default;
calibrated thresholds are chosen on train+val POINTS only, never on test sites).  Output: <out>/arms/<arm>/per_site.jsonl with counts keys
thr<t>_ocean{True,False} (same layout as run_testset).  Resumable.
Usage: python scripts/run_r3_eval.py --out runs/2026-11-28_r3"""
import argparse, glob, json, os, sys, time
import numpy as np, rasterio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, WEIGHTS, model, masks, metrics  # noqa
from run_testset import LAB, to_grid, test_rows  # noqa
FT = os.path.join(ROOT, "runs/2026-11-28_ft")
THR = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]; ARMS = ["A", "s0", "s1", "s2", "ens3", "dlrens"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--arms", default=",".join(ARMS)); a = ap.parse_args(); WRITE = a.arms.split(",")
for arm in ARMS: os.makedirs(os.path.join(a.out, "arms", arm), exist_ok=True)
done = lambda arm: {json.loads(l)["site"] for l in open(os.path.join(a.out, "arms", arm, "per_site.jsonl"))} if os.path.exists(os.path.join(a.out, "arms", arm, "per_site.jsonl")) else set()
mdl = model.load(); labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
W = {f"s{k}": os.path.join(a.out, f"seed{k}", "best.weights.h5") for k in range(3)}
assert all(os.path.exists(w) for w in W.values()), "train all 3 seeds first"
for r in test_rows():
    s = r["site"]
    if all(s in done(arm) for arm in WRITE): continue
    t0 = time.time()
    with rasterio.open(labf[s]) as L: lab = L.read(1); ltr = L.transform; lcrs = L.crs
    z = np.load(os.path.join(FT, "cache/test", s + ".npz")); feat = z["feat"]; nod = z["nod"]
    tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"])); ocean = masks.ocean_buffer(nod.shape, tr, crs)
    mdl.load_weights(WEIGHTS); P = {"A": model.predict_prob(feat, mdl=mdl)[0]}   # FIX 2026-11-29: reset to the released weights (the loop below leaves seed-2 weights loaded, so A was wrong for every site after the first)
    for k, w in W.items(): mdl.load_weights(w); P[k] = model.predict_prob(feat, mdl=mdl)[0]
    P["ens3"] = np.mean([P["s0"], P["s1"], P["s2"]], 0); P["dlrens"] = 0.5 * P["A"] + 0.5 * P["ens3"]
    for arm in WRITE:
        rec = dict(site=s, arm=arm, counts={})
        for t in THR:
            for use_ocean in (False, True):
                c = masks.classify(P[arm], t, nod | ocean if use_ocean else nod)
                rec["counts"][f"thr{t:g}_ocean{use_ocean}"] = metrics.confusion(to_grid(c, tr, crs, lab.shape, ltr, lcrs) == 1, lab)
        rec["sec"] = round(time.time() - t0, 1); open(os.path.join(a.out, "arms", arm, "per_site.jsonl"), "a").write(json.dumps(rec) + "\n")
    print(s, round(time.time() - t0), flush=True); del P
print("r3 eval done")
