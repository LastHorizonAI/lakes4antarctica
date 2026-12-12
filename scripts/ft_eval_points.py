"""Centre-pixel probabilities of one model on every cached point crop (train/val/heldout), for paired comparison.
Usage: python scripts/ft_eval_points.py --cache runs/X/cache --weights W.h5 --out runs/X/points_<name>.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, WEIGHTS, model as M  # noqa
from l4a.preprocess import normalize  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--weights", default=WEIGHTS)
ap.add_argument("--out", required=True); a = ap.parse_args()
mdl = M.load(a.weights)
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))) if r["split"] in ("train", "val", "heldout")]
res = {}
for i in range(0, len(rows), 2):
    b = [r for r in rows[i:i + 2] if os.path.exists(os.path.join(a.cache, "points", r["pid"] + ".npz"))]
    if not b: continue
    x = np.stack([normalize(np.load(os.path.join(a.cache, "points", r["pid"] + ".npz"))["feat"].astype("float32")) for r in b])
    if len(b) == 1: x = np.concatenate([x, x])
    p = np.asarray(mdl.predict_on_batch(x))[:len(b), 240, 240, 0]
    for r, v in zip(b, p): res[r["pid"]] = round(float(v), 5)
json.dump(dict(weights=os.path.relpath(os.path.abspath(a.weights), ROOT), prob=res), open(a.out, "w"))
print(len(res), "points")
