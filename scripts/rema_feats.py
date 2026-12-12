"""Round-4: REMA adapter channels (src/l4a/rema.py) for every crop that the adapter arm trains/evaluates on: labelset_v4 train/val/heldout points, pilot crops, trusted-v2 candidates.
Writes runs/2026-11-29_r4/rema/<pid>.npy (480x480x2 float16). Crop grid = UTM 10 m grid of the S2 tile (zone from the item name when known, else from longitude; <= 1 px registration error, irrelevant at the 610 m scale).
Resumable. Usage: python scripts/rema_feats.py"""
import csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, rema  # noqa
import labels_v4 as L4  # noqa
OUT = os.path.join(ROOT, "runs", "2026-11-29_r4", "rema"); os.makedirs(OUT, exist_ok=True)
jobs = []
for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))): jobs.append((r["pid"], r["x3031"], r["y3031"], float(r["lon"])))
pf = os.path.join(ROOT, "runs/2026-11-29_r4/pilot/pilot_labels.csv")
if os.path.exists(pf):
    for r in csv.DictReader(open(pf)): jobs.append((r["pid"], r["x3031"], r["y3031"], r["item"]))
cf = os.path.join(ROOT, "runs/2026-11-29_r4/trusted_v2/cands.jsonl")
if os.path.exists(cf):
    for l in open(cf):
        c = json.loads(l)
        if "error" not in c: jobs.append((c["pid"], c["x3031"], c["y3031"], c["item"]))
n = 0
for pid, x, y, k in jobs:
    f = os.path.join(OUT, pid + ".npy")
    if os.path.exists(f): continue
    item = k if isinstance(k, str) else f"_{int((k + 180) // 6) + 1:02d}DPG_"
    xs, ys = L4.crop_xy(dict(x3031=x, y3031=y), item); e = rema.channels(rema.dem_on(xs, ys)); np.save(f, e.astype("float16")); n += 1
    if n % 100 == 0: print(n, flush=True)
print("done", n, "new;", len(glob.glob(OUT + "/*.npy")), "total")
