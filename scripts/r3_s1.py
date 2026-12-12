"""Round 3: Sentinel-1 per-point slush/water check (free: Planetary Computer sentinel-1-grd, anonymous SAS token; no account).
For every train/val point of labels/labelset_v3.csv: take the S1 GRD scenes (HH) whose acquisition is within +-3 days of the
S2 date and covers the point; read a 1.2 km window around the point via the GCP transformer (scenes are not map-projected);
power = DN^2 (uncalibrated; only LOCAL CONTRASTS are used so the calibration LUT cancels):
  c_db    = 10 log10(mean power within 60 m of the point)
  ring_db = 10 log10(mean power in the 300-600 m ring)
  contrast_db = c_db - ring_db         (lake / specular water: strongly negative; slush & firn: near 0)
Default: train/val only (S1 only shapes TRAINING labels). `--splits heldout --outname s1_heldout.jsonl` is used ONLY by the trusted test set (a source there, never a training input). Resumable (appends to s1_points.jsonl).
Usage: python scripts/r3_s1.py --out runs/2026-11-28_r3"""
import argparse, concurrent.futures as cf, csv, json, os, sys, threading, time, urllib.request
import numpy as np, rasterio
from rasterio.transform import GCPTransformer
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"; TOK = {}; LOCK = threading.Lock()


def post(u, b):
    for k in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(u, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=90))
        except Exception:
            time.sleep(2 + 3 * k)
    raise RuntimeError("stac failed")


def token():
    with LOCK:
        if not TOK or time.time() - TOK["t"] > 1500:
            TOK.update(t=time.time(), v=json.load(urllib.request.urlopen("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-grd", timeout=60))["token"])
        return TOK["v"]


def measure(r):
    dt = np.datetime64(r["date"]); lon, lat = float(r["lon"]), float(r["lat"])
    s = post(PC, {"collections": ["sentinel-1-grd"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                  "datetime": f"{dt - 3}T00:00:00Z/{dt + 3}T23:59:59Z", "limit": 50})["features"]
    s = [f for f in s if "hh" in f["assets"]]
    rec = dict(pid=r["pid"], date=r["date"], n_scenes=len(s))
    if not s: return rec
    def gap(f): return abs((np.datetime64(f["properties"]["datetime"][:19]) - np.datetime64(r["date"] + "T12:00:00")) / np.timedelta64(1, "h"))
    out = []
    for f in sorted(s, key=gap)[:2]:
        sp = float(f["properties"].get("sar:pixel_spacing_range", 10) or 10); n = int(round(600 / sp)); nc = max(int(round(60 / sp)), 1)
        try:
            with rasterio.open(f["assets"]["hh"]["href"] + "?" + token()) as src:
                tr = GCPTransformer(src.gcps[0]); rr, cc = tr.rowcol([lon], [lat]); rr, cc = int(rr[0]), int(cc[0])
                if not (n <= rr < src.height - n and n <= cc < src.width - n): continue
                w = src.read(1, window=((rr - n, rr + n + 1), (cc - n, cc + n + 1))).astype("float64") ** 2
        except Exception as e:
            rec["err"] = f"{type(e).__name__}: {e}"[:120]; continue
        if (w > 0).mean() < 0.9: continue
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1] * sp; d = np.hypot(yy, xx)
        c = 10 * np.log10(w[d <= max(60, sp)].mean()); ring = 10 * np.log10(w[(d >= 300) & (d <= 600)].mean())
        out.append(dict(scene=f["id"][:60], mode=f["properties"]["sar:instrument_mode"], gap_h=round(gap(f), 1), c_db=round(c, 2), ring_db=round(ring, 2), contrast_db=round(c - ring, 2)))
    if out: rec.update(best=out[0], all=out)
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--splits", default="train,val"); ap.add_argument("--outname", default="s1_points.jsonl"); a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v3.csv"))) if r["split"] in a.splits.split(",")]
    f = os.path.join(a.out, a.outname); done = {json.loads(l)["pid"] for l in open(f)} if os.path.exists(f) else set()
    todo = [r for r in rows if r["pid"] not in done]; print(len(rows), "points,", len(todo), "to do", flush=True)
    with cf.ThreadPoolExecutor(a.threads) as ex, open(f, "a") as o:
        for i, rec in enumerate(ex.map(lambda r: _safe(r), todo)):
            o.write(json.dumps(rec) + "\n"); o.flush()
            if i % 25 == 0: print(i, rec["pid"], rec.get("best"), flush=True)


def _safe(r):
    try: return measure(r)
    except Exception as e: return dict(pid=r["pid"], date=r["date"], n_scenes=-1, err=f"{type(e).__name__}: {e}"[:150])


if __name__ == "__main__": main()
