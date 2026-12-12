"""Round-4 evaluation of ONE model (arm). Stages (each skipped if its output exists):
  points : centre-pixel prob on every cached label-point crop (886; same as ft_eval_points)           -> <out>/points_<name>.json
  v2     : centre-pixel prob on the NEW trusted-v2 candidate crops                                    -> <out>/v2_<name>.json
  sites  : full-scene prediction on DLR's test sites, confusion counts at thresholds 0.5..0.99          -> <out>/arms/<name>/per_site.jsonl  (same layout as run_r3_eval.py)
--weights W.h5 (base model; omit for DLR released = name 'A'), --adapter adapter.npy (REMA adapter; points + v2 only, no site stage: no REMA channels on most test sites).
Usage: python scripts/r4_eval_arm.py --name pilot_s0 --weights runs/2026-11-29_r4/pilot_s0/best.weights.h5 --out runs/2026-11-29_r4 --stages points,v2,sites"""
import argparse, csv, glob, json, os, sys, time
import numpy as np, rasterio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, WEIGHTS, model as M, masks, metrics  # noqa
from l4a.preprocess import normalize  # noqa
from run_testset import LAB, to_grid, test_rows  # noqa
FT = os.path.join(ROOT, "runs/2026-11-28_ft"); THR = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--weights", default=WEIGHTS); ap.add_argument("--adapter", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--stages", default="points,v2,sites"); a = ap.parse_args()
mdl = M.load(a.weights); wad = np.load(a.adapter).astype("float32") if a.adapter else None
get_e = lambda pid: np.load(os.path.join(ROOT, "runs/2026-11-29_r4/rema", pid + ".npy")).astype("float32") if os.path.exists(os.path.join(ROOT, "runs/2026-11-29_r4/rema", pid + ".npy")) else np.zeros((480, 480, 2), "float32")


def probs(pids, feat_of):
    res = {}
    for i in range(0, len(pids), 2):
        b = [p for p in pids[i:i + 2] if feat_of(p) is not None]
        if not b: continue
        x = np.stack([normalize(np.load(feat_of(p))["feat"].astype("float32")) for p in b])
        if wad is not None: x = x + np.einsum("bhwk,kc->bhwc", np.stack([get_e(p) for p in b]), wad)
        if len(b) == 1: x = np.concatenate([x, x])
        pr = np.asarray(mdl.predict_on_batch(x))[:len(b), 240, 240, 0]
        for p, v in zip(b, pr): res[p] = round(float(v), 5)
    return res


st = a.stages.split(","); os.makedirs(a.out, exist_ok=True)
if "points" in st and not os.path.exists(f"{a.out}/points_{a.name}.json"):
    rows = [r["pid"] for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))) if r["split"] in ("train", "val", "heldout")]
    fo = lambda p: (os.path.join(FT, "cache/points", p + ".npz") if os.path.exists(os.path.join(FT, "cache/points", p + ".npz")) else None)
    json.dump(dict(weights=a.weights, adapter=a.adapter, prob=probs(rows, fo)), open(f"{a.out}/points_{a.name}.json", "w")); print("points done", flush=True)
if "v2" in st and not os.path.exists(f"{a.out}/v2_{a.name}.json"):
    cf = os.path.join(ROOT, "runs/2026-11-29_r4/trusted_v2/cands.jsonl"); pids = [json.loads(l)["pid"] for l in open(cf) if "error" not in json.loads(l)]
    fo = lambda p: (os.path.join(ROOT, "runs/2026-11-29_r4/trusted_v2/points", p + ".npz") if os.path.exists(os.path.join(ROOT, "runs/2026-11-29_r4/trusted_v2/points", p + ".npz")) else None)
    json.dump(dict(weights=a.weights, adapter=a.adapter, prob=probs(pids, fo)), open(f"{a.out}/v2_{a.name}.json", "w")); print("v2 done", flush=True)
if "sites" in st:
    assert a.adapter is None, "no site stage for the adapter arm"
    od = os.path.join(a.out, "arms", a.name); os.makedirs(od, exist_ok=True); rf = os.path.join(od, "per_site.jsonl")
    done = {json.loads(l)["site"] for l in open(rf)} if os.path.exists(rf) else set()
    labf = {os.path.basename(f).split("_groundtruth")[0]: f for f in glob.glob(f"{LAB}/test/*.tif")}
    for r in test_rows():
        s = r["site"]
        if s in done: continue
        t0 = time.time()
        with rasterio.open(labf[s]) as L: lab = L.read(1); ltr = L.transform; lcrs = L.crs
        z = np.load(os.path.join(FT, "cache/test", s + ".npz")); feat = z["feat"]; nod = z["nod"]
        tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"])); ocean = masks.ocean_buffer(nod.shape, tr, crs)
        P = M.predict_prob(feat, mdl=mdl)[0]; rec = dict(site=s, arm=a.name, counts={})
        for t in THR:
            for use_ocean in (False, True):
                c = masks.classify(P, t, nod | ocean if use_ocean else nod)
                rec["counts"][f"thr{t:g}_ocean{use_ocean}"] = metrics.confusion(to_grid(c, tr, crs, lab.shape, ltr, lcrs) == 1, lab)
        rec["sec"] = round(time.time() - t0, 1); open(rf, "a").write(json.dumps(rec) + "\n"); print(s, round(time.time() - t0), flush=True); del P
print("eval arm done", a.name)
