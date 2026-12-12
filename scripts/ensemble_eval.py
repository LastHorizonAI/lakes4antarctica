"""Seed-ensemble evaluation (round 3 prep, free): average probabilities of several fine-tuned seeds (no new training),
then the same decision rule as run_testset (p>0.9, sieve, nodata+coastline exclusion) on the 17 DLR test sites from the
Step 3 feature cache; point probabilities = mean of the seeds' stored centre probabilities.
Groups: r1 (3 round-1 seeds), r2 (3 round-2 seeds), all6. Output runs/2026-11-28_r2/ens_<group>/per_site.jsonl + points_ens_<group>.json
Usage: python scripts/ensemble_eval.py --out runs/2026-11-28_r2"""
import argparse, glob, json, os, sys, time
import numpy as np, rasterio
from rasterio.warp import Resampling
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, model, masks, metrics  # noqa
from run_testset import LAB, to_grid, PAPER_SITES, test_rows  # noqa
FT = os.path.join(ROOT, "runs/2026-11-28_ft"); R2 = os.path.join(ROOT, "runs/2026-11-28_r2")
G = {"r1": [f"{FT}/seed{k}" for k in range(3)], "r2": [f"{R2}/seed{k}" for k in range(3)]}; G["all6"] = G["r1"] + G["r2"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
for g in G:
    pj = os.path.join(a.out, f"points_ens_{g}.json")
    if not os.path.exists(pj):
        P = [json.load(open(d.replace("/seed", "/points_seed") + ".json"))["prob"] for d in G[g]]
        json.dump({"prob": {k: float(np.mean([p[k] for p in P])) for k in P[0] if all(k in p for p in P)}, "members": G[g]}, open(pj, "w"))
mdl = model.load(); labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
for g in G: os.makedirs(os.path.join(a.out, "ens_" + g), exist_ok=True)
for r in test_rows():
    s = r["site"]; done = all(os.path.exists(os.path.join(a.out, "ens_" + g, "per_site.jsonl")) and
                              s in {json.loads(l)["site"] for l in open(os.path.join(a.out, "ens_" + g, "per_site.jsonl"))} for g in G)
    if done: continue
    t0 = time.time()
    with rasterio.open(labf[s]) as L: lab = L.read(1); ltr = L.transform; lcrs = L.crs
    z = np.load(os.path.join(FT, "cache/test", s + ".npz")); feat = z["feat"]; nod = z["nod"]
    tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"])); ocean = masks.ocean_buffer(nod.shape, tr, crs)
    probs = {}
    for d in G["all6"]:
        mdl.load_weights(os.path.join(d, "best.weights.h5")); probs[d] = model.predict_prob(feat, mdl=mdl)[0]
    for g in G:
        p = np.mean([probs[d] for d in G[g]], 0); rec = dict(site=s, group=g, members=len(G[g]), counts={})
        for use_ocean in (False, True):
            c = masks.classify(p, 0.9, nod | ocean if use_ocean else nod)
            rec["counts"][f"thr0.9_ocean{use_ocean}"] = metrics.confusion(to_grid(c, tr, crs, lab.shape, ltr, lcrs) == 1, lab)
        rec["sec"] = round(time.time() - t0, 1); open(os.path.join(a.out, "ens_" + g, "per_site.jsonl"), "a").write(json.dumps(rec) + "\n")
    print(s, round(time.time() - t0), flush=True); del probs
print("ensemble done")
