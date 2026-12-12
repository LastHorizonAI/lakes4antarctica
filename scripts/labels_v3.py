"""Labels v3 (round 2): consensus + physics + temporal labels for train/val point crops. Held-out labels untouched.
Stages:
  cropprobs : full 480x480 probabilities of the Step 3 seeds on every point crop -> <out>/cropprobs/<pid>.npz
  build     : dense masks <out>/dense/<pid>.npz (uint8: 0 not lake, 1 lake, 2 slush/transient candidate, 255 ignore)
              + labels/labelset_v3.csv (+ provenance json) + <out>/stats.json
Votes per pixel: DLR released (A, teacher in the Step 3 cache), our 3 Step-3 seeds, physics (Moussavi 2020 core rule:
NDWI_ice>0.18 & (B3-B4)>0.09, not rock/cloud), Chudley 2026 U-Net (p>0.5, Greenland-trained, independent).
  lake (1)     : A>0.9 & all seeds>0.9 & physics water
  not lake (0) : A<0.1 & all seeds<0.1 & not physics water & Chudley<0.5
  slush (2)    : A>0.9 & not physics water & Chudley<0.5 & 0.05<NDWI_ice<=0.18 (blue-ish, too weakly absorbing for
                 ponded water: Moussavi's 0.18 sits between the slush 99th and lake 5th percentiles)
  else 255 (ignore).
Point label (centre): AI label, overridden by a confident human label (train only); AI-unsure points get the consensus
label of the 3x3 centre if all 9 agree; AI L/N points whose 3x3 centre is unanimously the opposite consensus class are
dropped as conflicts (not flipped). Temporal: fraction of the season's mapped dates with A p>0.9 at the point
(maps/<shelf>/<season>/*_prob.tif; cloud pixels excluded) -> 'persist' column; a point labelled lake by consensus but
seen as lake on only 1 of >=2 valid dates and slush-like is set to slush.
Usage: python scripts/labels_v3.py --stage cropprobs|build --out runs/2026-11-28_r2/labels_v3"""
import argparse, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, physics  # noqa
FT = os.path.join(ROOT, "runs", "2026-11-28_ft"); R2 = os.path.join(ROOT, "runs", "2026-11-28_r2")
SEEDS = [os.path.join(FT, f"seed{s}", "best.weights.h5") for s in range(3)]


def stage_cropprobs(out):
    from l4a import model as M
    from l4a.preprocess import normalize
    D = os.path.join(out, "cropprobs"); os.makedirs(D, exist_ok=True)
    pids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(FT, "cache", "points", "*.npz")))
    todo = [p for p in pids if not os.path.exists(os.path.join(D, p + ".npz"))]
    if not todo: return
    mdl = M.load(); res = {p: {} for p in todo}
    for k, w in enumerate(SEEDS):
        mdl.load_weights(w)
        for i in range(0, len(todo), 2):
            b = todo[i:i + 2]
            x = np.stack([normalize(np.load(os.path.join(FT, "cache", "points", p + ".npz"))["feat"].astype("float32")) for p in b])
            if len(b) == 1: x = np.concatenate([x, x])
            pr = np.asarray(mdl.predict_on_batch(x))[:len(b), ..., 0]
            for p, v in zip(b, pr): res[p][f"s{k}"] = v.astype("float16")
        print("seed", k, "done", flush=True)
    for p in todo: np.savez_compressed(os.path.join(D, p + ".npz"), **res[p])


def season_stack(aoi, season):
    import rasterio
    d = os.path.join(ROOT, "maps", season) if aoi == "Nivlisen" else os.path.join(ROOT, "maps", aoi, season)
    return sorted(glob.glob(os.path.join(d, "20*_prob.tif")))


def temporal(r, cache):
    import rasterio
    key = (r["aoi"], r["season"])
    if key not in cache: cache[key] = season_stack(*key)
    x, y = float(r["x3031"]), float(r["y3031"]); lake = valid = 0
    for f in cache[key]:
        with rasterio.open(f) as s:
            row, col = s.index(x, y)
            if not (0 <= row < s.height and 0 <= col < s.width): continue
            v = s.read(1, window=((row, row + 1), (col, col + 1)))[0, 0]
        cf = f.replace("_prob.tif", "_cloudscl.tif"); cl = 0
        if os.path.exists(cf):
            with rasterio.open(cf) as s: cl = s.read(1, window=((row, row + 1), (col, col + 1)))[0, 0]
        if v == 255 or cl == 1: continue
        valid += 1; lake += int(v > 90)
    return lake, valid


def stage_build(out):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))))
    D = os.path.join(out, "dense"); os.makedirs(D, exist_ok=True)
    st = dict(points={}, pixels={}, by_aoi={}); tcache = {}; outrows = []
    for r in rows:
        r = dict(r); pid = r["pid"]; r.update(v3_label="", v3_source="", persist_lake="", persist_valid="", v3_center_votes="")
        fb = os.path.join(R2, "bands", "points", pid + ".npz"); fc = os.path.join(out, "cropprobs", pid + ".npz")
        fch = os.path.join(R2, "baselines", "chudley_crops", pid + ".npz"); ft = os.path.join(FT, "cache", "points", pid + ".npz")
        if r["split"] not in ("train", "val", "heldout") or not all(os.path.exists(f) for f in (fb, fc, fch, ft)):
            r["v3_source"] = "no_crop" if r["split"] in ("train", "val", "heldout") else "not_used"; outrows.append(r); continue
        B = np.load(fb)["bands"].astype("float32"); A = np.load(ft)["teacher"].astype("float32")
        S = np.load(fc); Sd = np.stack([S[k].astype("float32") for k in ("s0", "s1", "s2")]); C = np.load(fch)["prob"].astype("float32")
        b2, b3, b4, b8, b11, b12 = [B[..., i] for i in range(6)]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndi = (b2 - b4) / (b2 + b4); ndsi = (b3 - b11) / (b3 + b11)
        rock = (ndsi > 0.85) & (b2 < 0.4); cloud = b11 > 0.1
        phys = (ndi > 0.18) & ((b3 - b4) > 0.09) & ~rock & ~cloud
        fin = np.isfinite(b2)
        lake = (A > 0.9) & (Sd > 0.9).all(0) & phys & fin
        nol = (A < 0.1) & (Sd < 0.1).all(0) & ~phys & (C < 0.5) & fin
        slush = (A > 0.9) & ~phys & (C < 0.5) & (ndi > 0.05) & (ndi <= 0.18) & ~cloud & ~rock & fin
        M = np.full(A.shape, 255, "uint8"); M[nol] = 0; M[lake] = 1; M[slush] = 2
        lk, vd = temporal(r, tcache); r["persist_lake"], r["persist_valid"] = lk, vd
        c = M[239:242, 239:242].ravel(); cv = {int(k): int((c == k).sum()) for k in np.unique(c)}; r["v3_center_votes"] = json.dumps(cv)
        cons = int(c[0]) if (c == c[0]).all() and c[0] != 255 else None
        if cons == 1 and vd >= 2 and lk <= 1 and ndi[240, 240] <= 0.25: cons = 2   # seen once only + weak absorption
        if r["split"] == "heldout":
            r["v3_label"] = ""; r["v3_source"] = "heldout_untouched"
        else:
            np.savez_compressed(os.path.join(D, pid + ".npz"), mask=M)
            for k, n in ((0, "not"), (1, "lake"), (2, "slush"), (255, "ignore")):
                st["pixels"][n] = st["pixels"].get(n, 0) + int((M == k).sum())
                st["by_aoi"].setdefault(r["aoi"], {}).setdefault(n, 0); st["by_aoi"][r["aoi"]][n] += int((M == k).sum())
            ai = r["ai_label"]; h = r.get("human_label_strict", "") if r["split"] == "train" else ""
            cl = {0: "N", 1: "L", 2: "S"}.get(cons)
            if h in ("L", "N"): lab, src = h, "human_strict"
            elif ai in ("L", "N") and cl in ("L", "N") and cl != ai: lab, src = "", "conflict_dropped"
            elif ai in ("L", "N"): lab, src = ai, "ai" + ("+consensus" if cl == ai else "")
            elif cl: lab, src = cl, "consensus_from_unsure"
            else: lab, src = "", "unsure_no_consensus"
            if cl == "S" and src != "human_strict": lab, src = "S", src + "->slush"
            r["v3_label"], r["v3_source"] = lab, src
        st["points"].setdefault(r["split"], {}).setdefault(r["v3_source"], 0); st["points"][r["split"]][r["v3_source"]] += 1
        outrows.append(r)
    f = os.path.join(ROOT, "labels", "labelset_v3.csv")
    with open(f, "w", newline="") as o:
        w = csv.DictWriter(o, fieldnames=list(outrows[0].keys())); w.writeheader(); w.writerows(outrows)
    lab_counts = {}
    for r in outrows:
        if r["split"] in ("train", "val"): lab_counts.setdefault(r["split"], {}).setdefault(r["v3_label"] or "-", 0); lab_counts[r["split"]][r["v3_label"] or "-"] += 1
    st["point_labels"] = lab_counts
    st["by_aoi_slush_points"] = {a: sum(1 for r in outrows if r["aoi"] == a and r["v3_label"] == "S") for a in ("Nivlisen", "Riiser", "Baudouin-W", "Baudouin-E")}
    json.dump(st, open(os.path.join(out, "stats.json"), "w"), indent=1)
    json.dump(dict(created="2026-11-28 (America/Vancouver)", script="scripts/labels_v3.py", rules=__doc__,
                   inputs=["labels/labelset_v2.csv", "runs/2026-11-28_ft/cache/points (A teacher)", "runs/2026-11-28_ft/seed*/best.weights.h5",
                           "runs/2026-11-28_r2/bands/points", "runs/2026-11-28_r2/baselines/chudley_crops", "maps/**/_prob.tif"],
                   note="AI/consensus labels are NOT human-checked. Held-out labels are unchanged (evaluation only)."),
              open(os.path.join(ROOT, "labels", "labelset_v3.provenance.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); {"cropprobs": stage_cropprobs, "build": stage_build}[a.stage](a.out)
