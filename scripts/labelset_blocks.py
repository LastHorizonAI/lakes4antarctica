"""Freeze the Step 3 block split (5 km blocks) for Nivlisen, Riiser, Baudouin-W, Baudouin-E. Run ONCE, before any
training and before sampling; refuses to overwrite labels/split_v1.json.
- Nivlisen: lattice anchored at reviewer A's core origin (x=416630, y=2096245) so their 36 core blocks keep their ids
  (id = by*6+bx) and their held-out list (../internal-work/valid/heldout_blocks.json, seed 42) is kept as is.
- Other blocks (Nivlisen outside the core, other shelves): lattice anchored at each shelf grid's origin.
- Blocks touching a DLR *test* label footprint (Nivlisen-1-1/-1-2, Roi-1-1/-2/-3) -> 'excluded_testsite', except
  reviewer A's held-out core blocks, which stay 'heldout' so the held-out set matches theirs (flagged test_overlap).
- New blocks with >= 10% AOI cover: stratified by PolarLakes 2023/24 lake presence (DLR product, independent of our
  model), 30% held out per (shelf, stratum), seed 20261128; then 15% of the remaining train blocks -> 'val'
  (calibration / early stopping only). reviewer A core: 3 of its 18 train blocks -> 'val' with the same seed.
- Blocks overlapping a DLR *training* label footprint are flagged (dlr_train_overlap) for reporting."""
import glob, hashlib, json, os, random, sys
import numpy as np, rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, shelves
OUT = os.path.join(ROOT, "labels", "split_v1.json")
if os.path.exists(OUT):
    raise SystemExit(f"{OUT} exists: the split is frozen. Delete only with an explicit decision.")
SEED, HOLD, VAL, B = 20261128, 0.30, 0.15, 5000.0
POL_X0, POL_Y0 = 416630.0, 2096245.0
pol_held = set(json.load(open(os.path.join(ROOT, "..", "internal-work", "valid", "heldout_blocks.json"))))
LAB = os.path.join(ROOT, "data", "labels", "SGL-S2-train-test-data")
def fp(paths):
    out = []
    for p in paths:
        with rasterio.open(p) as s:
            out.append((os.path.basename(p), box(*transform_bounds(s.crs, "EPSG:3031", *s.bounds))))
    return out
test_fp = fp([p for p in glob.glob(f"{LAB}/test/*.tif") if os.path.basename(p).startswith(("Nivlisen", "Roi", "Riiser"))])
train_fp = fp([p for p in glob.glob(f"{LAB}/train/*.tif") if os.path.basename(p).startswith(("Nivlisen", "Roi", "Riiser"))])
PLREF = {"Nivlisen": os.path.join(ROOT, "data", "polarlakes_ref", "sum_2024.tif"),
         "Riiser": shelves.SHELVES["Riiser"]["ref"], "Baudouin-W": shelves.SHELVES["Baudouin-W"]["ref"],
         "Baudouin-E": shelves.SHELVES["Baudouin-E"]["ref"]}
blocks = {}
for sh in ["Nivlisen", "Riiser", "Baudouin-W", "Baudouin-E"]:
    geom = shelves.aoi_geom(sh)
    tr, shape, crs, aoi, _ = shelves.grid(sh)
    x0, y0 = (POL_X0, POL_Y0) if sh == "Nivlisen" else (tr.c, tr.f)
    l, b, r, t = geom.bounds
    with rasterio.open(PLREF[sh]) as pl:
        for by in range(int(np.floor((y0 - t) / B)), int(np.ceil((y0 - b) / B))):
            for bx in range(int(np.floor((l - x0) / B)), int(np.ceil((r - x0) / B))):
                bb = box(x0 + bx * B, y0 - (by + 1) * B, x0 + (bx + 1) * B, y0 - by * B)
                cov = geom.intersection(bb).area / bb.area
                if cov < 0.10:
                    continue
                win = rasterio.windows.from_bounds(*bb.bounds, transform=pl.transform)
                a = pl.read(1, window=win, boundless=True, fill_value=0)
                core = sh == "Nivlisen" and 0 <= bx < 6 and 0 <= by < 6
                key = f"Nivlisen-core:{by * 6 + bx}" if core else f"{sh}:{bx}:{by}"
                blocks[key] = dict(shelf=sh.split("-")[0], aoi=sh, bx=bx, by=by, bounds3031=[round(v, 1) for v in bb.bounds],
                                   aoi_cover=round(cov, 3), pl2324_lake_px=int((a > 0).sum()),
                                   reviewer_a_core=core,
                                   test_overlap=[n for n, g in test_fp if g.intersects(bb)],
                                   dlr_train_overlap=[n for n, g in train_fp if g.intersects(bb)])
rng = random.Random(SEED)
for k in sorted(blocks):
    v = blocks[k]
    if v["reviewer_a_core"]:      # keep reviewer A's held-out set intact; train blocks touching a test site are dropped
        held = int(k.split(":")[1]) in pol_held
        v["split"] = "heldout" if held else ("excluded_testsite" if v["test_overlap"] else "train")
    elif v["test_overlap"]:
        v["split"] = "excluded_testsite"
# new blocks: stratified hold-out
groups = {}
for k in sorted(blocks):
    v = blocks[k]
    if "split" in v: continue
    groups.setdefault((v["aoi"], v["pl2324_lake_px"] > 0), []).append(k)
for g in sorted(groups):
    ks = groups[g][:]; rng.shuffle(ks); n = max(1, round(HOLD * len(ks))) if len(ks) >= 3 else 0
    for i, k in enumerate(ks): blocks[k]["split"] = "heldout" if i < n else "train"
# validation from train blocks (per aoi, incl. reviewer A core: 3 of 18)
for aoi_ in ["Nivlisen-core", "Nivlisen", "Riiser", "Baudouin-W", "Baudouin-E"]:
    ks = sorted(k for k, v in blocks.items() if v["split"] == "train" and
                (k.startswith("Nivlisen-core") if aoi_ == "Nivlisen-core" else (v["aoi"] == aoi_ and not v["reviewer_a_core"])))
    rng.shuffle(ks); n = 3 if aoi_ == "Nivlisen-core" else max(1, round(VAL * len(ks)))
    for k in ks[:n]: blocks[k]["split"] = "val"
summary = {}
for v in blocks.values():
    s = summary.setdefault(v["aoi"], {}); s[v["split"]] = s.get(v["split"], 0) + 1
    s[v["split"] + "_with_pl_lakes"] = s.get(v["split"] + "_with_pl_lakes", 0) + (v["pl2324_lake_px"] > 0)
doc = dict(version="split_v1", created="2026-11-28 (America/Vancouver)", frozen=True, seed=SEED, block_m=B,
           heldout_frac_new=HOLD, val_frac_of_train=VAL, rule=__doc__, summary=summary, blocks=blocks)
s = json.dumps(doc, indent=1, sort_keys=True)
open(OUT, "w").write(s)
open(OUT + ".sha256", "w").write(hashlib.sha256(s.encode()).hexdigest() + "  split_v1.json\n")
print(json.dumps(summary, indent=1))
