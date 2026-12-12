"""Trusted test set v1 (rules: labels/trusted_v1/RULES.md, fixed before any model was scored).  Stages:
  multi : S2 physics (Moussavi 2020 rule) on every OTHER map-archive scene within +-20 d of the label date -> runs/2026-11-28_r3/trusted/multi.jsonl
  build : combine PHYS + MULTI + PolarLakes (2023/24) + S1 veto -> labels/trusted_v1/{points.csv, tricky.csv, expert_check.csv, stats.json}
Usage: python scripts/trusted_set.py --stage multi|build"""
import argparse, concurrent.futures as cf, csv, datetime as dt, glob, json, os, sys, threading
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess  # noqa
import labels_v4 as L4  # noqa
OUT = os.path.join(ROOT, "runs/2026-11-28_r3/trusted"); TR = os.path.join(ROOT, "labels/trusted_v1"); LOCK = threading.Lock(); ITEMS = {}


def phys3(b2, b3, b4, b11):
    """b*: 3x3 float arrays -> 'WATER' | 'DRY' | 'MIXED' | 'INVALID' (Moussavi 2020 S2 rule, rock/cloud masked)."""
    if not all(np.isfinite(x).all() for x in (b2, b3, b4, b11)): return "INVALID"
    if (b11 > 0.1).any(): return "INVALID"
    with np.errstate(divide="ignore", invalid="ignore"):
        ndi = (b2 - b4) / (b2 + b4); ndsi = (b3 - b11) / (b3 + b11)
    rock = (ndsi > 0.85) & (b2 < 0.4); w = (ndi > 0.18) & ((b3 - b4) > 0.09) & ~rock
    if (rock).any(): return "INVALID"
    return "WATER" if w.all() else ("DRY" if not w.any() else "MIXED")


def other_dates(r):
    d0 = dt.date.fromisoformat(r["date"]); d = os.path.join(ROOT, "maps", r["season"]) if r["aoi"] == "Nivlisen" else os.path.join(ROOT, "maps", r["aoi"], r["season"])
    out = []
    for f in sorted(glob.glob(os.path.join(d, "20*.json"))):
        di = dt.date.fromisoformat(os.path.basename(f)[:10])
        if di != d0 and abs((di - d0).days) <= 20: out.append((di.isoformat(), [t["item"] for t in json.load(open(f))["tiles"]]))
    return out


def one(r):
    x, y = float(r["x3031"]), float(r["y3031"]); lon, lat = float(r["lon"]), float(r["lat"]); res = []
    for date, ids in other_dates(r):
        vote = "NO_TILE"
        for iid in ids:
            try:
                with LOCK:
                    if iid not in ITEMS: ITEMS[iid] = stac.es_item(iid)
                it = ITEMS[iid]
                b = it.get("bbox")
                if b and not (b[0] - .01 <= lon <= b[2] + .01 and b[1] - .01 <= lat <= b[3] + .01): continue
                dn, tr, crs = preprocess.read_dn(it, (x - 2600, y - 2600, x + 2600, y + 2600), "EPSG:3031", 0)
                (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
                if not (1 <= rr < dn["green"].shape[0] - 1 and 1 <= cc < dn["green"].shape[1] - 1) or dn["green"][rr, cc] == 0: continue
                refl, off, why = preprocess.to_reflectance(dn, it); sl = (slice(rr - 1, rr + 2), slice(cc - 1, cc + 2))
                vote = phys3(*[np.asarray(refl[k])[sl].astype("float32") for k in ("blue", "green", "red", "swir16")]); break
            except Exception as e:
                vote = "ERR:" + type(e).__name__
        res.append(dict(date=date, vote=vote))
    return dict(pid=r["pid"], others=res)


def stage_multi(threads=3):
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, "multi.jsonl")
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))) if r["split"] == "heldout"]
    done = {json.loads(l)["pid"] for l in open(f)} if os.path.exists(f) else set(); todo = [r for r in rows if r["pid"] not in done]
    print(len(rows), "held-out points,", len(todo), "todo", flush=True)
    with cf.ThreadPoolExecutor(threads) as ex, open(f, "a") as o:
        for i, rec in enumerate(ex.map(one, todo)):
            o.write(json.dumps(rec) + "\n"); o.flush()
            if i % 20 == 0: print(i, rec, flush=True)


def stage_build():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))) if r["split"] == "heldout"]
    multi = {json.loads(l)["pid"]: json.loads(l)["others"] for l in open(os.path.join(OUT, "multi.jsonl"))}
    s1 = {}
    for l in open(os.path.join(ROOT, "runs/2026-11-28_r3/s1_heldout.jsonl")):
        j = json.loads(l); s1[j["pid"]] = j["best"]["contrast_db"] if j.get("best") else None
    items = {}
    for l in open(os.path.join(ROOT, "runs/2026-11-28_ft/cache/points_log.jsonl")):
        x = json.loads(l)
        if x.get("item"): items[x["pid"]] = x["item"]
    out, tricky = [], []
    for r in rows:
        pid = r["pid"]; fb = os.path.join(ROOT, "runs/2026-11-28_r2/bands/points", pid + ".npz")
        why = None; rec = dict(pid=pid, aoi=r["aoi"], season=r["season"], date=r["date"], block=r["block"], ai_label=r["ai_label"])
        if not os.path.exists(fb) or pid not in multi: why = "no_crop_or_multi"; phys = "NA"
        else:
            B = np.load(fb)["bands"].astype("float32")[239:242, 239:242]; phys = phys3(B[..., 0], B[..., 1], B[..., 2], B[..., 4])
        ov = [o["vote"] for o in multi.get(pid, []) if o["vote"] in ("WATER", "DRY", "MIXED")]
        rec.update(phys=phys, multi=",".join(ov), s1_contrast_db=s1.get(pid))
        pl = "NA"
        if r["season"] == "2023-24" and why is None:
            xs, ys = L4.crop_xy(r, items[pid]); sub = (slice(239, 242), slice(239, 242)); n = 0; cnt = []
            sh = L4.SHELF[r["aoi"]]
            for p in L4.pl_periods(r["date"]):
                f = os.path.join(L4.PL, sh, "biweekly_mosaics", str(p.year + (1 if p.month >= 11 else 0)), f"{p.year}-{p.month:02d}-{'01' if p.day == 1 else '16'}_max_extent.tif")
                if not os.path.exists(f): continue
                v = L4.sample(f, xs[sub], ys[sub], fill=255); cnt.append(int((v == 1).sum()))
            pl = "LAKE" if sum(c >= 5 for c in cnt) >= 2 else ("NOT" if len(cnt) >= 2 and sum(cnt) == 0 else "MIXED")
            rec["pl_counts"] = json.dumps(cnt)
        rec["pl"] = pl; c = rec["s1_contrast_db"]
        lab = None
        if why is None:
            if phys == "WATER" and ov and all(v == "WATER" for v in ov) and pl in ("NA", "LAKE"):
                lab = "L"
                if c is not None and c > 2.0: lab, why = None, "s1_veto_lake_brighter_than_surroundings"
            elif phys == "DRY" and ov and all(v == "DRY" for v in ov) and pl in ("NA", "NOT"):
                lab = "N"
                if c is not None and c < -4.0: lab, why = None, "s1_veto_notlake_darker_than_surroundings"
            else:
                why = "no_other_valid_scene" if not ov else ("phys_" + phys.lower() if phys not in ("WATER", "DRY") else "sources_disagree_or_mixed")
        rec["trusted"] = lab or ""; rec["reason"] = why or ""
        # hard disagreement: one source says lake, another not-lake
        votes = {phys, pl, *ov}; rec["hard_disagree"] = int(("WATER" in votes or "LAKE" in votes) and ("DRY" in votes or "NOT" in votes))
        out.append(rec)
        if not lab: tricky.append(rec)
    rng = np.random.default_rng(20261128); sel = []
    groups = {}
    for t in tricky: groups.setdefault(t["aoi"], []).append(t)
    quota = {a: max(3, round(50 * len(g) / len(tricky))) for a, g in groups.items()}
    for a_, g in groups.items():
        g = sorted(g, key=lambda t: (-t["hard_disagree"], t["pid"])); hd = [t for t in g if t["hard_disagree"]]; rest = [t for t in g if not t["hard_disagree"]]
        rng.shuffle(hd); rng.shuffle(rest); sel += (hd + rest)[:quota[a_]]
    sel = sel[:50]
    os.makedirs(TR, exist_ok=True)
    for name, data in (("points.csv", out), ("tricky.csv", tricky), ("expert_check.csv", sel)):
        with open(os.path.join(TR, name), "w", newline="") as o:
            w = csv.DictWriter(o, fieldnames=sorted({k for d in data for k in d}, key=lambda k: list(out[0].keys()).index(k) if k in out[0] else 99)); w.writeheader(); w.writerows(data)
    T = [o for o in out if o["trusted"]]; st = dict(n_heldout=len(out), n_trusted=len(T), n_lake=sum(o["trusted"] == "L" for o in T), n_not=sum(o["trusted"] == "N" for o in T), n_tricky=len(tricky),
        n_expert_check=len(sel), by_aoi_season={}, tricky_reasons={}, ai_label_agreement=dict(agree=sum(o["trusted"] == o["ai_label"] for o in T if o["ai_label"] in ("L", "N")), n=sum(1 for o in T if o["ai_label"] in ("L", "N"))))
    for o in out:
        k = f"{o['aoi']}|{o['season']}"; d = st["by_aoi_season"].setdefault(k, dict(L=0, N=0, tricky=0)); d[o["trusted"] or "tricky"] += 1
    for t in tricky: st["tricky_reasons"][t["reason"]] = st["tricky_reasons"].get(t["reason"], 0) + 1
    json.dump(st, open(os.path.join(TR, "stats.json"), "w"), indent=1); print(json.dumps(st, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--threads", type=int, default=3); a = ap.parse_args()
    stage_multi(a.threads) if a.stage == "multi" else stage_build()
