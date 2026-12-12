"""Trusted test set v2, stage GEN: NEW candidate points inside the frozen HELD-OUT blocks only (labels/split_v1.json split=='heldout'), seasons 2018/19-2023/24.
Per candidate it stores the model inputs (feature crop + 6-band crop, same formats as the label-point caches) and every source's vote (rules: labels/trusted_v2/RULES.md):
 PHYS  Moussavi-2020 S2 rule on the 3x3 centre of the point's own scene        MULTI other S2 scenes of the same shelf within +-20 days (<=3 dates)
 PL    PolarLakes bi-weekly maps (periods p-1,p,p+1)                           TUCK  Tuckett 2025 same-season annual max extent (seasons <= 2020/21)
 MELT  Picard melt flags (60 days)                                             LS    Landsat-8/9 L2 scene within +-3 days (centre 30 m pixel, same rule family)
Never uses any model prediction (no DLR, no seed). Resumable (cands.jsonl). Usage: python scripts/trusted_v2_gen.py --out runs/2026-11-29_r4/trusted_v2 --n 320"""
import zlib, argparse, concurrent.futures as cf, datetime as dt, json, os, sys, threading, time, urllib.request
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess, melt  # noqa
import labels_v4 as L4  # noqa
from ft_cache import crop_at  # noqa
from trusted_set import phys3  # noqa
import pilot_crops_v5 as PC5  # noqa  (pl_file, lake_cells)
LOCK = threading.Lock(); ITEMS = {}; TOK = {}
WEIGHT = {"Nivlisen": 0.35, "Riiser": 0.25, "Baudouin-E": 0.25, "Baudouin-W": 0.15}
PERIODS = [dt.date(y if m >= 11 else y + 1, m, d) for y in range(2018, 2024) for m, d in ((12, 1), (12, 16), (1, 1), (1, 16), (2, 1), (2, 16))]
PCURL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def pc_post(b):
    for k in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(PCURL, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=90))
        except Exception: time.sleep(2 + 3 * k)
    raise RuntimeError("pc stac failed")


def pc_token():
    with LOCK:
        if not TOK or time.time() - TOK["t"] > 1500: TOK.update(t=time.time(), v=json.load(urllib.request.urlopen("https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2", timeout=60))["token"])
        return TOK["v"]


def item(iid):
    with LOCK:
        if iid not in ITEMS: ITEMS[iid] = stac.es_item(iid)
    return ITEMS[iid]


def vote_scene(it, x, y, lon, lat):
    """phys3 vote of one S2 scene at the point (3x3), or None if the point is not covered."""
    b = it.get("bbox")
    if b and not (b[0] - .01 <= lon <= b[2] + .01 and b[1] - .01 <= lat <= b[3] + .01): return None
    dn, tr, crs = preprocess.read_dn(it, (x - 2600, y - 2600, x + 2600, y + 2600), "EPSG:3031", 0)
    (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
    if not (1 <= rr < dn["green"].shape[0] - 1 and 1 <= cc < dn["green"].shape[1] - 1) or dn["green"][rr, cc] == 0: return None
    refl, off, why = preprocess.to_reflectance(dn, it); sl = (slice(rr - 1, rr + 2), slice(cc - 1, cc + 2))
    return phys3(*[np.asarray(refl[k])[sl].astype("float32") for k in ("blue", "green", "red", "swir16")])


def landsat_vote(x, y, lon, lat, date):
    d = dt.date.fromisoformat(date); r = pc_post({"collections": ["landsat-c2-l2"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                                                  "datetime": f"{d - dt.timedelta(days=3)}T00:00:00Z/{d + dt.timedelta(days=3)}T23:59:59Z", "limit": 30})["features"]
    r = [f for f in r if f["properties"].get("eo:cloud_cover", 100) < 60]
    r.sort(key=lambda f: abs((dt.date.fromisoformat(f["properties"]["datetime"][:10]) - d).days))
    for f in r[:3]:
        try:
            out = {}
            for k in ("blue", "green", "red", "swir16"):
                with rasterio.open(f["assets"][k]["href"] + "?" + pc_token()) as s:
                    (ux,), (uy,) = wtransform("EPSG:3031", s.crs, [x], [y]); rr, cc = s.index(ux, uy)
                    if not (0 <= rr < s.height and 0 <= cc < s.width): raise ValueError("outside")
                    out[k] = float(s.read(1, window=((rr, rr + 1), (cc, cc + 1)))[0, 0]) * 2.75e-5 - 0.2; raw = s.read(1, window=((rr, rr + 1), (cc, cc + 1)))[0, 0]
                    if raw == 0: raise ValueError("fill")
            b2, b3, b4, b11 = out["blue"], out["green"], out["red"], out["swir16"]
            if b11 > 0.1: v = "INVALID"
            else:
                ndi = (b2 - b4) / (b2 + b4); w = ndi > 0.18 and (b3 - b4) > 0.09; v = "WATER" if w else "DRY"
            return dict(vote=v, scene=f["id"], gap_days=abs((dt.date.fromisoformat(f["properties"]["datetime"][:10]) - d).days))
        except Exception as e:
            continue
    return dict(vote="NONE")


def tuckett_votes(xs, ys, sy):
    f = os.path.join(PC5.TUCK, f"ANT_WIDE_{sy}_{sy + 1}_30m_raster.tif")
    if not os.path.exists(f): return None
    cx, cy = xs[240, 240], ys[240, 240]; near = [L4.sample(f, np.array([[cx + dx]]), np.array([[cy + dy]]), fill=0)[0, 0] == 1 for dx in (-30, 0, 30) for dy in (-30, 0, 30)]
    far = [L4.sample(f, np.array([[cx + dx]]), np.array([[cy + dy]]), fill=0)[0, 0] == 1 for dx in (-60, -30, 0, 30, 60) for dy in (-60, -30, 0, 30, 60)]
    return dict(near_any=bool(any(near)), far_any=bool(any(far)))


def pl_decide(r, xs, ys):
    sh = L4.SHELF[r["aoi"]]; per = []
    for p in L4.pl_periods(r["date"]):
        f = PC5.pl_file(sh, p)
        if not os.path.exists(f): continue
        v = L4.sample(f, xs[239:242, 239:242], ys[239:242, 239:242], fill=255); per.append(int((v == 1).sum()) if (v != 255).all() else -1)
    return per


def one(q, a, rng_seed):
    rng = np.random.default_rng(rng_seed); pid = q["pid"]; rec = dict(pid=pid, aoi=q["aoi"], x3031=q["x"], y3031=q["y"])
    try:
        (lon,), (lat,) = wtransform("EPSG:3031", "EPSG:4326", [q["x"]], [q["y"]]); p = q["period"]; end = p + dt.timedelta(days=14)
        its = [i for i in stac.es_search([lon - .03, lat - .015, lon + .03, lat + .015], f"{p}T00:00:00Z/{end}T23:59:59Z") if i["properties"].get("eo:cloud_cover", 100) < 50]
        rng.shuffle(its); got = None
        for it0 in its:
            it = item(it0["id"]); b = it.get("bbox")
            if b and not (b[0] - .01 <= lon <= b[2] + .01 and b[1] - .01 <= lat <= b[3] + .01): continue
            try: dn, tr, crs = preprocess.read_dn(it, (q["x"] - 2600, q["y"] - 2600, q["x"] + 2600, q["y"] + 2600), "EPSG:3031", 0)
            except rasterio.errors.WindowError: continue
            (ux,), (uy,) = wtransform("EPSG:3031", crs, [q["x"]], [q["y"]]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
            if not (0 <= rr < dn["green"].shape[0] and 0 <= cc < dn["green"].shape[1]) or dn["green"][rr, cc] == 0: continue
            refl, off, why = preprocess.to_reflectance(dn, it); got = (it, refl, rr, cc, off); break
        if got is None: raise RuntimeError("no usable item")
        it, refl, rr, cc, off = got; date = it["properties"]["datetime"][:10]; sy = int(date[:4]) if int(date[5:7]) >= 11 else int(date[:4]) - 1
        feat = crop_at(preprocess.features(refl), rr, cc); B = crop_at(np.stack([refl[k] for k in stac.BANDS], -1), rr, cc)
        if np.isnan(feat[..., 0]).mean() > 0.3: raise RuntimeError("nan crop")
        r = dict(x3031=q["x"], y3031=q["y"], aoi=q["aoi"], date=date); xs, ys = L4.crop_xy(r, it["id"])
        b2, b3, b4, b8, b11, b12 = [B[239:242, 239:242, i] for i in range(6)]; phys = phys3(b2, b3, b4, b11)
        # other S2 dates +-20 days
        d0 = dt.date.fromisoformat(date); cand = stac.es_search([lon - .03, lat - .015, lon + .03, lat + .015], f"{d0 - dt.timedelta(days=20)}T00:00:00Z/{d0 + dt.timedelta(days=20)}T23:59:59Z")
        bydate = {}
        for c in cand:
            dd = c["properties"]["datetime"][:10]
            if dd != date and c["properties"].get("eo:cloud_cover", 100) < 50: bydate.setdefault(dd, []).append(c["id"])
        multi = []
        for dd in sorted(bydate, key=lambda s_: abs((dt.date.fromisoformat(s_) - d0).days))[:3]:
            v = "NO_TILE"
            for iid in bydate[dd]:
                try:
                    vv = vote_scene(item(iid), q["x"], q["y"], lon, lat)
                    if vv is not None: v = vv; break
                except Exception as e: v = "ERR:" + type(e).__name__
            multi.append(dict(date=dd, vote=v))
        pl = pl_decide(dict(aoi=q["aoi"], date=date), xs, ys); tk = tuckett_votes(xs, ys, sy); md = melt.melt_days(lon, lat, date, 60); ls = landsat_vote(q["x"], q["y"], lon, lat, date)
        np.savez_compressed(os.path.join(a.out, "points", pid + ".npz"), feat=feat.astype("float16"))
        os.makedirs(os.path.join(a.out, "bands", "points"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "bands", "points", pid + ".npz"), bands=B.astype("float16"), off=off, baseline=stac.baseline(it), date=date)
        rec.update(item=it["id"], date=date, season=f"{sy}-{sy + 1}", sy=sy, lon=lon, lat=lat, phys=phys, multi=multi, pl=pl, tuck=tk, melt_days60=md, ls=ls, lake_centred=bool(q["lake_centred"]))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=320); ap.add_argument("--seed", type=int, default=20261129); ap.add_argument("--threads", type=int, default=3); a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    sp = json.load(open(os.path.join(ROOT, "labels/split_v1.json")))["blocks"]; held = {}
    for b in sp.values():
        if b["split"] == "heldout": held.setdefault(b["aoi"], []).append(b["bounds3031"])
    # leak guard: the centre must lie in a held-out block AND outside the +-2.7 km footprint of every train/val point crop of labelset_v4 (so no training crop contains this pixel);
    # the round-4 pilot crops never touch held-out blocks (pilot_crops_v5 guard).
    import csv
    tv = [(float(r["x3031"]), float(r["y3031"])) for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))) if r["split"] in ("train", "val")]
    inblk = lambda x, y, aoi: any(b[0] <= x < b[2] and b[1] <= y < b[3] for b in held[aoi])
    ok = lambda x, y: not any(abs(x - px) < 2700 and abs(y - py) < 2700 for px, py in tv)
    rng = np.random.default_rng(a.seed); plan = []
    for aoi, w in WEIGHT.items():
        n = int(round(a.n * w)); shelf = L4.SHELF[aoi]; cells = {}
        for i in range(n):
            okp = [q_ for q_ in PERIODS if os.path.exists(PC5.pl_file(shelf, q_))]; p = okp[int(rng.integers(len(okp)))]; want = rng.random() < 0.35
            for _ in range(400):
                if want:
                    if p not in cells: cells[p] = PC5.lake_cells(shelf, p)
                    c = cells[p]
                    if len(c) == 0: want = False; continue
                    x, y = c[int(rng.integers(len(c)))]
                    if not any(b[0] <= x < b[2] and b[1] <= y < b[3] for b in held[aoi]): continue
                else:
                    b = held[aoi][int(rng.integers(len(held[aoi])))]; x, y = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])
                if ok(x, y) and inblk(x, y, aoi): plan.append(dict(pid=f"T2_{aoi}_{i:03d}", aoi=aoi, x=float(x), y=float(y), period=p, lake_centred=want)); break
    print(len(plan), "planned", flush=True)
    f = os.path.join(a.out, "cands.jsonl"); done = {json.loads(l)["pid"] for l in open(f)} if os.path.exists(f) else set(); out = open(f, "a")
    todo = [q for q in plan if q["pid"] not in done]
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for k, rec in enumerate(ex.map(lambda q: one(q, a, zlib.crc32(q["pid"].encode())), todo)):
            out.write(json.dumps(rec) + "\n"); out.flush()
            if k % 10 == 0: print(k, len(todo), {kk: rec.get(kk) for kk in ("pid", "date", "phys", "pl", "error")}, flush=True)


if __name__ == "__main__": main()
