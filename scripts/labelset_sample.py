"""Stratified blind sampling of label points on Nivlisen, Riiser, Baudouin-W/E from our corrected maps.
Frozen split: labels/split_v1.json (blocks). Output: labels/points_v1.csv (+ .json params). Run after mapping.
Strata (from OUR corrected-input maps; the stratum is never shown to the labeller):
  L  p >= 0.90 (model lake)          U  0.30 <= p < 0.90 (uncertain; slush often here)   B  p < 0.30 (background)
  H_frozen   p < 0.30 but inside the season's max lake extent (frozen-over / drained lake candidates)
  H_shadow   SCL 2 (dark area / topographic shadow) or 3 (cloud shadow)
  H_cloudedge within 300 m of an SCL cloud edge (classes 8/9/10), either side
  H_sclwater SCL 6 (ESA water) with p < 0.90 (ESA and the U-Net disagree)
  H_rock     within 150 m of SCL 5 (rock / bare) and p < 0.90 (blue ice, rock shadow, melt at nunataks)
  D_reviewer_a  Nivlisen dates reviewer A also mapped: lake in ours but not in reviewer A's OLD (double-offset) map
  D_polfix   Nivlisen dates in reviewer A's FIXED maps (step2_fixed): ours and theirs disagree, either direction
Blocks with split 'excluded_testsite' are never sampled. Minimum 150 m between points of the same date."""
import csv, glob, json, os, random, sys
import numpy as np, rasterio, rasterio.warp
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT, shelves
SEED = 20261128
TARGET = {"Nivlisen": 200, "Riiser": 180, "Baudouin-W": 100, "Baudouin-E": 150}
FRAC = {"L": .21, "U": .17, "B": .15, "H_frozen": .08, "H_shadow": .08, "H_cloudedge": .08, "H_sclwater": .06,
        "H_rock": .06, "D_reviewer_a": .05, "D_polfix": .05}
SPLIT = json.load(open(os.path.join(ROOT, "labels", "split_v1.json")))["blocks"]
B, PX0, PY0 = 5000.0, 416630.0, 2096245.0
REVIEWER_A = os.path.join(ROOT, "..", "internal-work", "step2")
PTR = rasterio.transform.from_origin(PX0, PY0, 10, 10)

def block_of(aoi, x, y, tr):
    if aoi == "Nivlisen":
        bx, by = int(np.floor((x - PX0) / B)), int(np.floor((PY0 - y) / B))
        if 0 <= bx < 6 and 0 <= by < 6: return f"Nivlisen-core:{by * 6 + bx}"
        return f"Nivlisen:{bx}:{by}"
    return f"{aoi}:{int(np.floor((x - tr.c) / B))}:{int(np.floor((tr.f - y) / B))}"

params = dict(seed=SEED, target=TARGET, frac=FRAC, doc=__doc__)
OUTCSV = os.environ.get("LABELSET_OUT", os.path.join(ROOT, "labels", "points_v1.csv"))
ONLY = os.environ.get("LABELSET_AOIS")      # dry runs only, e.g. "Riiser"
for aoi, n_aoi in TARGET.items():
    if ONLY and aoi not in ONLY.split(","): continue
    rng = np.random.default_rng([SEED, list(TARGET).index(aoi)])   # independent per AOI (shelves can be sampled as maps finish)
    rows = []
    sdir = shelves.SHELVES[aoi]["out"]
    dates = sorted(glob.glob(os.path.join(sdir, "20??-??", "20??-??-??_lakes090.tif")))
    if aoi == "Nivlisen":   # Nivlisen: all 12 mapped dates
        pass
    if not dates: print("no maps for", aoi); continue
    fr = dict(FRAC)
    if aoi != "Nivlisen": fr["U"] += fr.pop("D_reviewer_a") + fr.pop("D_polfix")
    quota = {k: int(round(v * n_aoi)) for k, v in fr.items()}
    per_date = {}
    for lp in dates:
        d = os.path.basename(lp)[:10]; season = lp.split(os.sep)[-2]
        with rasterio.open(lp) as s: lab = s.read(1); tr = s.transform
        with rasterio.open(lp.replace("_lakes090", "_prob")) as s: p = s.read(1)
        with rasterio.open(lp.replace("_lakes090", "_scl")) as s: scl = s.read(1)
        with rasterio.open(os.path.join(os.path.dirname(lp), "season_max_lakes090.tif")) as s: smax = s.read(1) == 1
        valid = lab != 255
        # eligible blocks mask (not excluded, in split)
        rr, cc = np.mgrid[0:lab.shape[0]:50, 0:lab.shape[1]:50]
        xs, ys = rasterio.transform.xy(tr, rr.ravel(), cc.ravel())
        okc = np.array([SPLIT.get(block_of(aoi, x, y, tr), {}).get("split") in ("train", "val", "heldout")
                        for x, y in zip(xs, ys)]).reshape(rr.shape)
        ok = np.kron(okc, np.ones((50, 50), bool))[: lab.shape[0], : lab.shape[1]] & valid
        pf = np.where(p == 255, 0, p).astype("float32") / 100
        cloud = np.isin(scl, [8, 9, 10])
        m = {"L": (lab == 1), "U": (pf >= .3) & (pf < .9) & (lab != 1), "B": pf < .3,
             "H_frozen": (pf < .3) & smax & (lab != 1), "H_shadow": np.isin(scl, [2, 3]),
             "H_cloudedge": ndimage.binary_dilation(cloud, iterations=30) & ~ndimage.binary_erosion(cloud, iterations=30),
             "H_sclwater": (scl == 6) & (pf < .9), "H_rock": ndimage.binary_dilation(scl == 5, iterations=15) & (pf < .9) & (scl != 5)}
        if aoi == "Nivlisen" and os.path.exists(os.path.join(REVIEWER_A, f"{d}.npz")):
            z = np.load(os.path.join(REVIEWER_A, f"{d}.npz"))
            pol = np.zeros(lab.shape, "uint8")
            rasterio.warp.reproject(z["cls"].astype("uint8"), pol, src_transform=PTR, src_crs="EPSG:3031",
                                    dst_transform=tr, dst_crs="EPSG:3031", resampling=rasterio.enums.Resampling.nearest,
                                    src_nodata=None)
            pv = np.zeros(lab.shape, "uint8")
            rasterio.warp.reproject(z["valid"].astype("uint8"), pv, src_transform=PTR, src_crs="EPSG:3031",
                                    dst_transform=tr, dst_crs="EPSG:3031", resampling=rasterio.enums.Resampling.nearest)
            m["D_reviewer_a"] = (lab == 1) & (pol == 0) & (pv == 1)
        else:
            pol = pv = None
        fx = os.path.join(REVIEWER_A + "_fixed", f"{d}.npz")
        if aoi == "Nivlisen" and os.path.exists(fx):
            z = np.load(fx); pf2 = np.zeros(lab.shape, "uint8"); pv2 = np.zeros(lab.shape, "uint8")
            for src, dst in ((z["cls"].astype("uint8"), pf2), (z["valid"].astype("uint8"), pv2)):
                rasterio.warp.reproject(src, dst, src_transform=PTR, src_crs="EPSG:3031", dst_transform=tr,
                                        dst_crs="EPSG:3031", resampling=rasterio.enums.Resampling.nearest)
            m["D_polfix"] = ((lab == 1) != (pf2 == 1)) & (pv2 == 1) & valid
            del pf2, pv2
        pools, counts = {}, {}
        for k, v in m.items():
            idx = np.flatnonzero(v & ok); counts[k] = int(idx.size)
            idx = rng.permutation(idx)[:5000] if idx.size > 5000 else rng.permutation(idx)
            fl = lambda a: a.ravel()[idx]
            pools[k] = dict(idx=idx, p=fl(pf), lab=fl(lab), scl=fl(scl),
                            pol=None if pol is None else fl(pol), pv=None if pv is None else fl(pv))
        per_date[d] = dict(season=season, m=pools, tr=tr, W=lab.shape[1])
        del lab, p, pf, scl, smax, valid, ok, m, pol, pv
        print(aoi, d, counts, flush=True)
    taken = {d: [] for d in per_date}
    n_before = len(rows)
    def nonempty(st): return any(st in P["m"] and P["m"][st]["idx"].size for P in per_date.values())
    short = sum(q for st, q in quota.items() if not nonempty(st))
    for st in ("U", "L", "B"):          # quota of strata with no candidates goes to U, L, B
        if short <= 0: break
        quota[st] += short // 3 + (1 if st == "U" else 0) * (short % 3); 
    for st in [k for k in quota if not nonempty(k)]: quota[st] = 0
    params.setdefault("quota", {})[aoi] = dict(quota)
    for st, q in quota.items():
        if q == 0: continue
        ds = [d for d in per_date if st in per_date[d]["m"] and per_date[d]["m"][st]["idx"].size]
        if not ds: print(aoi, st, "no candidates"); continue
        alloc = {d: q // len(ds) for d in ds}
        for d in rng.choice(ds, q - sum(alloc.values()), replace=False if q - sum(alloc.values()) <= len(ds) else True):
            alloc[d] += 1
        for d, k in alloc.items():
            P = per_date[d]; Q = P["m"][st]; W = P["W"]; got = 0
            for j, idx in enumerate(Q["idx"]):
                if got >= k: break
                r, c = divmod(int(idx), W)
                if any((r - r2) ** 2 + (c - c2) ** 2 < 15 ** 2 for r2, c2 in taken[d]): continue
                taken[d].append((r, c)); got += 1
                x, y = rasterio.transform.xy(P["tr"], r, c)
                bk = block_of(aoi, x, y, P["tr"])
                rows.append(dict(shelf=aoi.split("-")[0], aoi=aoi, date=d, season=P["season"], stratum=st,
                                 x3031=round(x, 1), y3031=round(y, 1), row=r, col=c, block=bk, split=SPLIT[bk]["split"],
                                 our_prob=round(float(Q["p"][j]), 2), our_pred=int(Q["lab"][j] == 1),
                                 scl=int(Q["scl"][j]),
                                 reviewer_a_pred="" if Q["pol"] is None or not Q["pv"][j] else int(Q["pol"][j])))
    del per_date
    random.Random(SEED + list(TARGET).index(aoi)).shuffle(rows)
    code = {"Nivlisen": "NV", "Riiser": "RI", "Baudouin-W": "BW", "Baudouin-E": "BE"}[aoi]
    for i, r in enumerate(rows): r["pid"] = f"{code}{i:03d}"
    cols = ["pid", "shelf", "aoi", "date", "season", "stratum", "x3031", "y3031", "row", "col", "block", "split",
            "our_prob", "our_pred", "scl", "reviewer_a_pred"]
    with open(os.path.join(ROOT, "labels", f"points_v1_{aoi}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({k: r[k] for k in cols}) for r in rows]
    print(aoi, "points", len(rows), flush=True)
# combined file (whatever shelves are done)
allr = []
for aoi in TARGET:
    fp = os.path.join(ROOT, "labels", f"points_v1_{aoi}.csv")
    if os.path.exists(fp): allr += list(csv.DictReader(open(fp)))
if allr:
    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, list(allr[0].keys())); w.writeheader(); [w.writerow(r) for r in allr]
pf_ = os.path.join(ROOT, "labels", "points_v1_params.json")
old_ = json.load(open(pf_)) if os.path.exists(pf_) else {}
old_.update({k: v for k, v in params.items() if k != "quota"}); old_.setdefault("quota", {}).update(params.get("quota", {}))
json.dump(old_, open(pf_, "w"), indent=1)
print("combined points", len(allr))
