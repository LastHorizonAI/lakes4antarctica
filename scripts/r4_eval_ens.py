"""Round-4: test-site evaluation of the pre-declared EXTRA arms of the pilot: pilot_ens (mean prob of the pilot seeds) and pilot_dlrens (0.5*A + 0.5*pilot_ens).
Same decision rule/layout as run_r3_eval.py -> <out>/arms/{pilot_ens,pilot_dlrens}/per_site.jsonl. Resumable. Usage: python scripts/r4_eval_ens.py --out runs/2026-11-29_r4 --seeds 0,1,2"""
import argparse, glob, json, os, sys, time
import numpy as np, rasterio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, model, masks, metrics  # noqa
from run_testset import LAB, to_grid, test_rows  # noqa
FT = os.path.join(ROOT, "runs/2026-11-28_ft"); THR = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]; ARMS = ["pilot_ens", "pilot_dlrens"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="0,1,2"); a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]; W = {s: os.path.join(a.out, f"pilot_{s}", "best.weights.h5") for s in seeds}; assert all(os.path.exists(w) for w in W.values())
for arm in ARMS: os.makedirs(os.path.join(a.out, "arms", arm), exist_ok=True)
done = lambda arm: {json.loads(l)["site"] for l in open(os.path.join(a.out, "arms", arm, "per_site.jsonl"))} if os.path.exists(os.path.join(a.out, "arms", arm, "per_site.jsonl")) else set()
mdl = model.load(); labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
for r in test_rows():
    s = r["site"]
    if all(s in done(arm) for arm in ARMS): continue
    t0 = time.time()
    with rasterio.open(labf[s]) as L: lab = L.read(1); ltr = L.transform; lcrs = L.crs
    z = np.load(os.path.join(FT, "cache/test", s + ".npz")); feat = z["feat"]; nod = z["nod"]
    tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"])); ocean = masks.ocean_buffer(nod.shape, tr, crs)
    mdl.load_weights(model.WEIGHTS if hasattr(model, "WEIGHTS") else __import__("l4a").WEIGHTS); A = model.predict_prob(feat, mdl=mdl)[0]; Ps = []
    for k, w in W.items(): mdl.load_weights(w); Ps.append(model.predict_prob(feat, mdl=mdl)[0])
    ens = np.mean(Ps, 0); P = {"pilot_ens": ens, "pilot_dlrens": 0.5 * A + 0.5 * ens}
    for arm in ARMS:
        rec = dict(site=s, arm=arm, counts={})
        for t in THR:
            for use_ocean in (False, True):
                c = masks.classify(P[arm], t, nod | ocean if use_ocean else nod)
                rec["counts"][f"thr{t:g}_ocean{use_ocean}"] = metrics.confusion(to_grid(c, tr, crs, lab.shape, ltr, lcrs) == 1, lab)
        rec["sec"] = round(time.time() - t0, 1); open(os.path.join(a.out, "arms", arm, "per_site.jsonl"), "a").write(json.dumps(rec) + "\n")
    print(s, round(time.time() - t0), flush=True); del P
print("ens eval done")
