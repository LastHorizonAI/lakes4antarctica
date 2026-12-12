"""Labels v4 (round 3): multi-date + physics agreement labels. Held-out labels untouched.  Usage:
  python scripts/labels_v4.py --out runs/2026-11-28_r3/labels_v4        (dense masks + labels/labelset_v4.csv + stats.json)
Pixel masks for train/val point crops (uint8: 1 lake, 0 not lake, 2 slush candidate, 255 ignore):
  votes  = number of dates in a +-1 bi-weekly window (PolarLakes, 2023/24 crops: periods p-1, p, p+1; CC-BY-4.0, DLR/Baumhoer 2026)
           or in +-20 days (every other crop: DLR-released-model season maps maps/**/_prob.tif >0.9, cloud pixels excluded)
           on which the pixel is lake.   (the S2 date itself is one of the dates for the season maps)
  lake   (1)   : votes >= 2  AND physics water (Moussavi-2020 core rule: NDWI_ice>0.18 & B3-B4>0.09, not rock/cloud)
  not lake (0) : votes == 0  AND NOT physics water AND DLR A < 0.1 AND Chudley(2026) < 0.5
  slush  (2)   : A > 0.9 AND NOT physics water AND Chudley < 0.5 AND 0.05 < NDWI_ice <= 0.18 (blue-ish but too weakly absorbing)
                 [+ Dell-2024 slush frequency prior, only if --dell is given]
  else 255 (ignore: sources disagree)  -- the model is only pulled where the independent rules agree.
No fine-tuned seed of ours is used as a voter (v3 used them; v4 does not).  Point labels follow the v3 rules (AI label, human strict
override, conflicts dropped, unsure + unanimous 3x3 consensus kept) on the NEW centre consensus; S1 flags are applied later (r3_s1_filter).
Crop georeferencing: crops sit on the S2 tile (UTM) 10 m grid with the point's pixel at (240,240); pixel centre = floor(x/10)*10+5.
"""
import argparse, csv, glob, json, os, re, sys, datetime as dt
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT  # noqa
FT = os.path.join(ROOT, "runs", "2026-11-28_ft"); R2 = os.path.join(ROOT, "runs", "2026-11-28_r2"); PL = os.path.join(ROOT, "data", "polarlakes_r3")
SHELF = {"Nivlisen": "Nivlisen", "Riiser": "Riiser", "Baudouin-W": "Baudouin", "Baudouin-E": "Baudouin"}


def crop_xy(r, item):
    """EPSG:3031 x,y of every pixel centre of the 480x480 crop."""
    zone = int(re.search(r"_(\d{2})[C-X][A-Z]{2}_", item).group(1)); crs = f"EPSG:327{zone:02d}"
    (ux,), (uy,) = wtransform("EPSG:3031", crs, [float(r["x3031"])], [float(r["y3031"])])
    cx, cy = np.floor(ux / 10) * 10 + 5, np.floor(uy / 10) * 10 + 5
    j, i = np.meshgrid(np.arange(480), np.arange(480))
    X = (cx + (j - 240) * 10.0).ravel(); Y = (cy - (i - 240) * 10.0).ravel()
    x, y = wtransform(crs, "EPSG:3031", X.tolist(), Y.tolist())
    return np.array(x).reshape(480, 480), np.array(y).reshape(480, 480)


def sample(path, xs, ys, fill=255):
    """Nearest-neighbour sample of a EPSG:3031 raster at the crop pixel centres."""
    with rasterio.open(path) as s:
        t = s.transform; col = np.floor((xs - t.c) / t.a).astype(int); row = np.floor((ys - t.f) / t.e).astype(int)
        ok = (row >= 0) & (row < s.height) & (col >= 0) & (col < s.width); out = np.full(xs.shape, fill, "uint8")
        if ok.any():
            r0, r1, c0, c1 = row[ok].min(), row[ok].max() + 1, col[ok].min(), col[ok].max() + 1
            w = s.read(1, window=((r0, r1), (c0, c1))); out[ok] = w[row[ok] - r0, col[ok] - c0]
    return out


def pl_periods(date):
    d = dt.date.fromisoformat(date); k = 1 if d.day <= 15 else 16; p = dt.date(d.year, d.month, k); ps = [p]
    prev = p - dt.timedelta(days=1); ps.insert(0, dt.date(prev.year, prev.month, 1 if prev.day <= 15 else 16))
    nxt = p + dt.timedelta(days=16 if k == 1 else 17); ps.append(dt.date(nxt.year, nxt.month, 1 if nxt.day <= 15 else 16))
    return ps


def votes_polarlakes(r, xs, ys):
    sh = SHELF[r["aoi"]]; lake = np.zeros(xs.shape, int); n = 0; ins = np.zeros(xs.shape, bool)
    for p in pl_periods(r["date"]):
        f = os.path.join(PL, sh, "biweekly_mosaics", str(p.year + (1 if p.month >= 11 else 0)), f"{p.isoformat()[:8]}{'01' if p.day == 1 else '02'}_max_extent.tif")
        f = os.path.join(PL, sh, "biweekly_mosaics", str(p.year + (1 if p.month >= 11 else 0)), f"{p.year}-{p.month:02d}-{'01' if p.day == 1 else '16'}_max_extent.tif")
        if not os.path.exists(f): continue
        v = sample(f, xs, ys, fill=255); n += 1; lake += (v == 1); ins |= v != 255
    return lake, n, ins


def votes_maps(r, xs, ys):
    d0 = dt.date.fromisoformat(r["date"]); d = os.path.join(ROOT, "maps", r["season"]) if r["aoi"] == "Nivlisen" else os.path.join(ROOT, "maps", r["aoi"], r["season"])
    lake = np.zeros(xs.shape, int); n = 0
    for f in sorted(glob.glob(os.path.join(d, "20*_prob.tif"))):
        di = dt.date.fromisoformat(os.path.basename(f)[:10])
        if abs((di - d0).days) > 20: continue
        v = sample(f, xs, ys); cl = sample(f.replace("_prob.tif", "_cloudscl.tif"), xs, ys, fill=0) if os.path.exists(f.replace("_prob.tif", "_cloudscl.tif")) else 0
        ok = (v != 255) & (cl != 1); lake += ok & (v > 90); n += 1
    return lake, n, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v3.csv"))))
    items = {}
    for l in open(os.path.join(FT, "cache", "points_log.jsonl")):
        x = json.loads(l)
        if x.get("item"): items[x["pid"]] = x["item"]
    D = os.path.join(a.out, "dense"); os.makedirs(D, exist_ok=True)
    st = dict(points={}, pixels={}, by_aoi={}, src_counts={}); outrows = []
    for r in rows:
        r = dict(r); pid = r["pid"]; r.update(v4_label="", v4_source="", v4_votes_src="", v4_center_votes="")
        fb = os.path.join(R2, "bands", "points", pid + ".npz"); fch = os.path.join(R2, "baselines", "chudley_crops", pid + ".npz")
        ft = os.path.join(FT, "cache", "points", pid + ".npz")
        if r["split"] != "train" and r["split"] != "val" or not all(os.path.exists(f) for f in (fb, fch, ft)) or pid not in items:
            r["v4_source"] = "not_used"; outrows.append(r); continue
        fd = os.path.join(D, pid + ".npz")
        if os.path.exists(fd): M = np.load(fd)["mask"]; src = str(np.load(fd)["src"])
        else:
            B = np.load(fb)["bands"].astype("float32"); A = np.load(ft)["teacher"].astype("float32"); C = np.load(fch)["prob"].astype("float32")
            b2, b3, b4, b8, b11, b12 = [B[..., i] for i in range(6)]
            with np.errstate(divide="ignore", invalid="ignore"):
                ndi = (b2 - b4) / (b2 + b4); ndsi = (b3 - b11) / (b3 + b11)
            rock = (ndsi > 0.85) & (b2 < 0.4); cloud = b11 > 0.1
            phys = (ndi > 0.18) & ((b3 - b4) > 0.09) & ~rock & ~cloud; fin = np.isfinite(b2)
            xs, ys = crop_xy(r, items[pid])
            pl_ok = r["season"] == "2023-24"
            votes, nd, _ = (votes_polarlakes if pl_ok else votes_maps)(r, xs, ys); src = "polarlakes" if pl_ok else "dlr_season_maps"
            lake = (votes >= 2) & phys & fin
            nol = (votes == 0) & ~phys & (A < 0.1) & (C < 0.5) & fin
            slush = (A > 0.9) & ~phys & (C < 0.5) & (ndi > 0.05) & (ndi <= 0.18) & ~cloud & ~rock & fin
            M = np.full(A.shape, 255, "uint8"); M[nol] = 0; M[lake] = 1; M[slush] = 2
            np.savez_compressed(fd, mask=M, src=src, votes=votes.astype("uint8"), n_dates=nd)
        for k, n in ((0, "not"), (1, "lake"), (2, "slush"), (255, "ignore")):
            st["pixels"][n] = st["pixels"].get(n, 0) + int((M == k).sum())
            st["by_aoi"].setdefault(r["aoi"], {}).setdefault(n, 0); st["by_aoi"][r["aoi"]][n] += int((M == k).sum())
        st["src_counts"][src] = st["src_counts"].get(src, 0) + 1
        c = M[239:242, 239:242].ravel(); cv = {int(k): int((c == k).sum()) for k in np.unique(c)}; r["v4_center_votes"] = json.dumps(cv); r["v4_votes_src"] = src
        cons = int(c[0]) if (c == c[0]).all() and c[0] != 255 else None
        ai = r["ai_label"]; h = r.get("human_label_strict", "") if r["split"] == "train" else ""; cl = {0: "N", 1: "L", 2: "S"}.get(cons)
        if h in ("L", "N"): lab, so = h, "human_strict"
        elif ai in ("L", "N") and cl in ("L", "N") and cl != ai: lab, so = "", "conflict_dropped"
        elif ai in ("L", "N"): lab, so = ai, "ai" + ("+consensus" if cl == ai else "")
        elif cl: lab, so = cl, "consensus_from_unsure"
        else: lab, so = "", "unsure_no_consensus"
        if cl == "S" and so != "human_strict": lab, so = "S", so + "->slush"
        r["v4_label"], r["v4_source"] = lab, so
        st["points"].setdefault(r["split"], {}).setdefault(so, 0); st["points"][r["split"]][so] += 1; outrows.append(r)
    f = os.path.join(ROOT, "labels", "labelset_v4.csv")
    with open(f, "w", newline="") as o:
        w = csv.DictWriter(o, fieldnames=list(outrows[0].keys())); w.writeheader(); w.writerows(outrows)
    lc = {}
    for r in outrows:
        if r["split"] in ("train", "val"): lc.setdefault(r["split"], {}).setdefault(r["v4_label"] or "-", 0); lc[r["split"]][r["v4_label"] or "-"] += 1
    st["point_labels"] = lc; st["v3_point_labels_for_comparison"] = {}
    for r in outrows:
        if r["split"] in ("train", "val"): st["v3_point_labels_for_comparison"].setdefault(r["split"], {}).setdefault(r["v3_label"] or "-", 0); st["v3_point_labels_for_comparison"][r["split"]][r["v3_label"] or "-"] += 1
    json.dump(st, open(os.path.join(a.out, "stats.json"), "w"), indent=1); print(json.dumps(st, indent=1))


if __name__ == "__main__": main()
