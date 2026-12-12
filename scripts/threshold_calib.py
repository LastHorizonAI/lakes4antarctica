"""Cheap threshold check using ONLY training-side blocks (split in train/val; held-out and excluded_testsite blocks are
never touched), AI-only labels (L vs N; unsure dropped), our corrected-input probability at the point.
Two sets: 'val' (validation blocks only; tiny, 4 lakes) and 'train+val' (all non-held-out blocks; model v1 sample + reviewer A's
points where we mapped that date). Indicative only: labels are AI-made, sample is stratified (not area-weighted)."""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT
ALL = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v1.csv")))
       if r["ai_label"] in ("L", "N") and r["our_prob"] != ""]
def sweep(rows):
    y = np.array([r["ai_label"] == "L" for r in rows]); p = np.array([float(r["our_prob"]) for r in rows]); out = []
    for t in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        pr = p > t; tp = int((pr & y).sum()); fp = int((pr & ~y).sum()); fn = int((~pr & y).sum())
        out.append(dict(t=t, tp=tp, fp=fp, fn=fn, f1=round(2 * tp / (2 * tp + fp + fn), 3) if tp else 0.0))
    return dict(n=len(rows), n_lake=int(y.sum()), sweep=out)
sets = {"val_model": [r for r in ALL if r["source"] == "model_v1" and r["split"] == "val"],
        "train+val_model": [r for r in ALL if r["source"] == "model_v1" and r["split"] in ("train", "val")],
        "train+val_model+reviewer_a": [r for r in ALL if r["split"] in ("train", "val")]}
out = {k: sweep(v) for k, v in sets.items()}
out["note"] = __doc__
json.dump(out, open(os.path.join(ROOT, "labels", "threshold_calib_v1.json"), "w"), indent=1)
for k, v in out.items():
    if k != "note": print(k, v["n"], v["n_lake"], [(s["t"], s["f1"], s["fp"], s["fn"]) for s in v["sweep"]])
