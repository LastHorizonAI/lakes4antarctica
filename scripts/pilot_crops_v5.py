"""Round-4 CPU pilot data (labels v5): ~2x more training crops from PolarLakes seasons 2017/18-2022/23 on the 3 AOIs (none overlaps our 2023-26 point set).
Label rules = labels v4 (PolarLakes >=2 of 3 periods AND Moussavi-2020 physics -> lake; PL none AND not physics AND DLR A<0.1 -> not lake; A>0.9 & not physics &
NDWI_ice 0.05-0.18 -> slush; else ignore) PLUS two independent gates (labels v5):
  (T) Tuckett et al. 2025 (CC-BY-4.0, Landsat-8, 30 m) annual max meltwater extent of the SAME season (seasons 2013/14-2020/21 only): a lake pixel must lie within 1 Landsat pixel (30 m)
      of Tuckett meltwater, else it becomes ignore (255).  Seasons 2021/22-2022/23: no Tuckett -> not applied (flag recorded).
  (M) Picard 2025 passive-microwave melt flags: a lake pixel in a crop whose 25 km cell has NO melt day in the 60 days up to the S2 date (and valid data) becomes ignore.
No Chudley / AI / human labels / Dell (blocked) / DLR-as-label (DLR A is used only to label confident not-lake pixels, as in v4 and as teacher).
Positions: ~35% centred on PolarLakes persistent-lake cells, ~65% random in train blocks. Leak guard: a crop is rejected if its +-2.5 km square intersects ANY block that is not 'train'
in labels/split_v1.json (held-out, val, DLR test-site blocks).
Usage: nohup python scripts/pilot_crops_v5.py --out runs/2026-11-29_r4/pilot --n 340 > ... &   (restartable; skips finished crops)"""
import argparse, csv, datetime as dt, json, os, sys, time
import numpy as np, rasterio
from rasterio.warp import transform as wtransform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT, stac, preprocess, model, melt  # noqa
import labels_v4 as L4  # noqa
from ft_cache import crop_at  # noqa
SEASONS = [2017, 2018, 2019, 2020, 2021, 2022]
PERIODS = [dt.date(y if m >= 11 else y + 1, m, d) for y in SEASONS for m, d in ((12, 1), (12, 16), (1, 1), (1, 16), (2, 1), (2, 16))]
TUCK = os.path.join(ROOT, "data", "tuckett")
WEIGHT = {"Nivlisen": 0.5, "Riiser": 0.15, "Baudouin-W": 0.15, "Baudouin-E": 0.2}


def pl_file(shelf, p): return os.path.join(L4.PL, shelf, "biweekly_mosaics", str(p.year + (1 if p.month >= 11 else 0)), f"{p.year}-{p.month:02d}-{'01' if p.day == 1 else '16'}_max_extent.tif")


def lake_cells(shelf, p, step=8):
    """decimated coordinates (x,y 3031) of cells that are lake in >=2 of periods p-1,p,p+1"""
    ps = L4.pl_periods(p.isoformat()); acc = None; t = None
    for q in ps:
        f = pl_file(shelf, q)
        if not os.path.exists(f): continue
        with rasterio.open(f) as s:
            v = s.read(1, out_shape=(s.height // step, s.width // step), resampling=rasterio.enums.Resampling.nearest); t = s.transform * s.transform.scale(step, step)
        acc = (v == 1).astype(int) if acc is None else acc + (v == 1)
    if acc is None: return np.zeros((0, 2))
    r, c = np.nonzero(acc >= 2); x, y = rasterio.transform.xy(t, r, c); return np.stack([x, y], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=340); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--prefix", default="P5"); a = ap.parse_args()
    for d in ("points", "dense"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    sp = json.load(open(os.path.join(ROOT, "labels/split_v1.json")))["blocks"]
    excl = [b["bounds3031"] for b in sp.values() if b["split"] != "train"]; train = {}
    for k, b in sp.items():
        if b["split"] == "train": train.setdefault(b["aoi"], []).append(b["bounds3031"])
    rng = np.random.default_rng(a.seed); mdl = model.load(); lab_f = os.path.join(a.out, "pilot_labels.csv")
    rows = list(csv.DictReader(open(lab_f))) if os.path.exists(lab_f) else []; done_pids = {r["pid"] for r in rows}
    ok = lambda x, y: not any(not (x + 2500 < e[0] or x - 2500 > e[2] or y + 2500 < e[1] or y - 2500 > e[3]) for e in excl)
    plan = []; per_aoi = {k: int(round(a.n * w)) for k, w in WEIGHT.items()}
    for aoi, n in per_aoi.items():
        shelf = L4.SHELF[aoi]; cells = {}
        for i in range(n):
            okp = [q_ for q_ in PERIODS if os.path.exists(pl_file(shelf, q_))]; p = okp[int(rng.integers(len(okp)))]; want_lake = rng.random() < 0.35
            for _ in range(200):
                if want_lake:
                    if p not in cells: cells[p] = lake_cells(shelf, p)
                    c = cells[p]
                    if len(c) == 0: want_lake = False; continue
                    x, y = c[int(rng.integers(len(c)))]
                    if not any(b[0] <= x < b[2] and b[1] <= y < b[3] for b in train[aoi]): continue
                else:
                    b = train[aoi][int(rng.integers(len(train[aoi])))]; x, y = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])
                if ok(x, y): plan.append(dict(pid=f"{a.prefix}_{aoi}_{i:03d}", aoi=aoi, shelf=shelf, x=float(x), y=float(y), period=p, lake_centred=want_lake)); break
    print(len(plan), "planned positions", flush=True)
    log = open(os.path.join(a.out, "pilot_log.jsonl"), "a"); items = {}
    for k, q in enumerate(plan):
        pid = q["pid"]
        if os.path.exists(os.path.join(a.out, "dense", pid + ".npz")) or pid in {json.loads(l)["pid"] for l in open(os.path.join(a.out, "pilot_log.jsonl")) if l.strip()}: continue
        rec = dict(pid=pid); t0 = time.time()
        try:
            (lon,), (lat,) = wtransform("EPSG:3031", "EPSG:4326", [q["x"]], [q["y"]]); p = q["period"]; end = p + dt.timedelta(days=14)
            its = [i for i in stac.es_search([lon - .03, lat - .015, lon + .03, lat + .015], f"{p}T00:00:00Z/{end}T23:59:59Z") if i["properties"].get("eo:cloud_cover", 100) < 50]
            rng.shuffle(its); got = None
            for it in its:
                it = stac.es_item(it["id"]); b = it.get("bbox")
                if b and not (b[0] - .01 <= lon <= b[2] + .01 and b[1] - .01 <= lat <= b[3] + .01): continue
                try: dn, tr, crs = preprocess.read_dn(it, (q["x"] - 2600, q["y"] - 2600, q["x"] + 2600, q["y"] + 2600), "EPSG:3031", 0)
                except rasterio.errors.WindowError: continue
                (ux,), (uy,) = wtransform("EPSG:3031", crs, [q["x"]], [q["y"]]); rr, cc = rasterio.transform.rowcol(tr, ux, uy)
                if not (0 <= rr < dn["green"].shape[0] and 0 <= cc < dn["green"].shape[1]) or dn["green"][rr, cc] == 0: continue
                refl, off, why = preprocess.to_reflectance(dn, it); got = (it, refl, rr, cc); break
            if got is None: raise RuntimeError("no usable item")
            it, refl, rr, cc = got; feat = crop_at(preprocess.features(refl), rr, cc); Bn = crop_at(np.stack([refl[k_] for k_ in stac.BANDS], -1), rr, cc)
            A = model.predict_prob(feat, mdl=mdl)[0].astype("float32"); date = it["properties"]["datetime"][:10]
            sy = int(date[:4]) if int(date[5:7]) >= 11 else int(date[:4]) - 1; season = f"{sy}-{sy + 1}"
            r = dict(x3031=q["x"], y3031=q["y"], aoi=q["aoi"], date=date, season=season)
            xs, ys = L4.crop_xy(r, it["id"]); votes, nd, _ = L4.votes_polarlakes(r, xs, ys)
            if nd < 2: raise RuntimeError(f"only {nd} PolarLakes periods")
            b2, b3, b4, b8, b11, b12 = [Bn[..., i] for i in range(6)]
            with np.errstate(divide="ignore", invalid="ignore"): ndi = (b2 - b4) / (b2 + b4); ndsi = (b3 - b11) / (b3 + b11)
            rock = (ndsi > 0.85) & (b2 < 0.4); cloud = b11 > 0.1; phys = (ndi > 0.18) & ((b3 - b4) > 0.09) & ~rock & ~cloud; fin = np.isfinite(b2)
            lake = (votes >= 2) & phys & fin; tk = os.path.join(TUCK, f"ANT_WIDE_{sy}_{sy + 1}_30m_raster.tif"); tuck_applied = os.path.exists(tk); n_tuck_drop = 0
            if tuck_applied:
                tv = np.zeros(xs.shape, bool)
                for dx in (-30, 0, 30):
                    for dy in (-30, 0, 30): tv |= L4.sample(tk, xs + dx, ys + dy, fill=0) == 1
                n_tuck_drop = int((lake & ~tv).sum()); lake &= tv
            (lon_c,), (lat_c,) = wtransform("EPSG:3031", "EPSG:4326", [q["x"]], [q["y"]]); md = melt.melt_days(lon_c, lat_c, date, 60); melt_gate = md == 0
            n_melt_drop = int(lake.sum()) if melt_gate else 0
            if melt_gate: lake[:] = False
            M = np.full(A.shape, 255, "uint8"); M[(votes == 0) & ~phys & (A < 0.1) & fin] = 0; M[lake] = 1
            M[(A > 0.9) & ~phys & (ndi > 0.05) & (ndi <= 0.18) & ~cloud & ~rock & fin] = 2
            c = M[239:242, 239:242].ravel(); lab = {0: "N", 1: "L", 2: "S"}.get(int(c[0])) if (c == c[0]).all() and c[0] != 255 else None
            rec.update(item=it["id"], date=date, label=lab, season=season, tuck=tuck_applied, tuck_drop_px=n_tuck_drop, melt_days60=md, melt_drop_px=n_melt_drop, nan_frac=round(float(np.isnan(feat[..., 0]).mean()), 3), lake_px=int((M == 1).sum()), n_pl_periods=int(nd))
            if lab and np.isnan(feat[..., 0]).mean() < 0.3:
                np.savez_compressed(os.path.join(a.out, "points", pid + ".npz"), feat=feat.astype("float16"), teacher=A.astype("float16"))
                np.savez_compressed(os.path.join(a.out, "dense", pid + ".npz"), mask=M, src="polarlakes_v5")
                rows.append(dict(pid=pid, aoi=q["aoi"], shelf=q["shelf"], date=date, season=season, split="train", v4_label=lab, v4_source="pilot_v5", lake_centred=int(q["lake_centred"]), x3031=q["x"], y3031=q["y"], item=it["id"], tuck=int(tuck_applied), melt_days60=md))
                with open(lab_f, "w", newline="") as o: w = csv.DictWriter(o, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:200]
        rec["sec"] = round(time.time() - t0, 1); log.write(json.dumps(rec) + "\n"); log.flush()
        if k % 10 == 0: print(k, len(plan), rec, flush=True)
    print("kept", len(rows), {l: sum(r["v4_label"] == l for r in rows) for l in "LNS"})


if __name__ == "__main__": main()
