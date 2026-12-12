"""Merge our fresh sample (labels/points_v1.csv + AI-visual labels labels/labels_ai_visual_v1.txt) with reviewer A's
300 Nivlisen points (read-only; AI-visual labels, their old sample) into labels/labelset_v1.csv (+ .geojson).
Adds reviewer A old/fixed predictions at each point, our prediction at reviewer A's points where we mapped that date,
lon/lat, and the frozen split. ALL labels are AI-only (AI assistant visual, blind) unless human_label is filled."""
import csv, glob, json, os, sys
import numpy as np, rasterio, pyproj
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, shelves
L = os.path.join(ROOT, "labels"); NW = os.path.join(ROOT, "..", "internal-work")
SPLIT = json.load(open(os.path.join(L, "split_v1.json")))["blocks"]
PTR = rasterio.transform.from_origin(416630, 2096245, 10, 10)
toll = pyproj.Transformer.from_crs(3031, 4326, always_xy=True).transform
def pol_at(sub, d, x, y):
    f = os.path.join(NW, sub, f"{d}.npz")
    if not os.path.exists(f): return ""
    z = np.load(f); r, c = rasterio.transform.rowcol(PTR, x, y)
    if not (0 <= r < 3000 and 0 <= c < 3000) or not z["valid"][r, c]: return ""
    return int(z["cls"][r, c])
def ours_at(aoi, d, x, y):
    fs = glob.glob(os.path.join(shelves.SHELVES[aoi]["out"], "20??-??", f"{d}_lakes090.tif"))
    if not fs: return "", ""
    with rasterio.open(fs[0]) as s: v = next(s.sample([(x, y)]))[0]
    with rasterio.open(fs[0].replace("_lakes090", "_prob")) as s: p = next(s.sample([(x, y)]))[0]
    return ("" if v == 255 else int(v)), ("" if p == 255 else round(p / 100, 2))
ai = {}
for l in open(os.path.join(L, "labels_ai_visual_v1.txt")):
    if l.strip() and not l.startswith("#"):
        pid, lab = l.split()[:2]; ai[pid] = lab
out = []; dropped = []
for r in csv.DictReader(open(os.path.join(L, "points_v1.csv"))):
    # drop points we could not label (no 10 m chip, e.g. at the edge of the S2 swath) and any point that landed in an
    # excluded_testsite block (the sampler's 50 px coarse block mask can spill over a block border)
    if r["split"] == "excluded_testsite" or r["pid"] not in ai:
        dropped.append(dict(r, reason="excluded_testsite block" if r["split"] == "excluded_testsite" else "no chip / unlabelled")); continue
    x, y = float(r["x3031"]), float(r["y3031"]); lon, lat = toll(x, y)
    out.append(dict(r, source="model_v1", lon=round(lon, 6), lat=round(lat, 6),
                    reviewer_a_fixed_pred=pol_at("step2_fixed", r["date"], x, y) if r["aoi"] == "Nivlisen" else "",
                    ai_label=ai.get(r["pid"], ""), labeller="AI assistant (AI, blind visual, NOT human-checked)" if r["pid"] in ai else "",
                    human_label=""))
for r in csv.DictReader(open(os.path.join(NW, "valid", "nivlisen_validation_points_2026-11-28.csv"))):
    x, y = float(r["x3031"]), float(r["y3031"]); bk = f"Nivlisen-core:{r['block']}"
    op, pp = ours_at("Nivlisen", r["date"], x, y)
    out.append(dict(pid=r["pid"], shelf="Nivlisen", aoi="Nivlisen", date=r["date"], season=r["season"].replace("/", "-"),
                    stratum="reviewer_a_" + r["stratum"], x3031=x, y3031=y, row="", col="", block=bk,
                    split=SPLIT.get(bk, {}).get("split", r["split"]), our_prob=pp, our_pred=op, scl="",
                    reviewer_a_pred=r["pred"], reviewer_a_fixed_pred=pol_at("step2_fixed", r["date"], x, y), source="reviewer_a_v1",
                    lon=r["lon"], lat=r["lat"], ai_label=r["label"], labeller=r["labeller"], human_label=""))
if dropped:
    with open(os.path.join(L, "dropped_points_v1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(dropped[0].keys())); w.writeheader(); [w.writerow(x) for x in dropped]
cols = ["pid", "source", "shelf", "aoi", "date", "season", "stratum", "split", "block", "x3031", "y3031", "lon", "lat",
        "row", "col", "our_prob", "our_pred", "scl", "reviewer_a_pred", "reviewer_a_fixed_pred", "ai_label", "labeller", "human_label"]
with open(os.path.join(L, "labelset_v1.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({k: r.get(k, "") for k in cols}) for r in out]
gj = dict(type="FeatureCollection", features=[dict(type="Feature", geometry=dict(type="Point", coordinates=[float(r["lon"]), float(r["lat"])]),
          properties={k: r.get(k, "") for k in cols if k not in ("lon", "lat")}) for r in out])
json.dump(gj, open(os.path.join(L, "labelset_v1.geojson"), "w"))
import collections
print(len(out), collections.Counter((r["source"], r["shelf"], r["ai_label"]) for r in out))
