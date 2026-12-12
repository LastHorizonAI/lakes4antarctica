"""Lakes round-3 shared evaluation harness (spec: ../lakes-r3-eval-harness-design.md, incl. the internal reviewer decisions Dec 6).

PRE-DECLARED (written 2026-12-09 before any candidate was scored with this harness; do not change after seeing results):
  Metric      : pixel F1 at p > 0.9 with the ocean/coastline mask (masks.ocean_buffer), confusion counts POOLED over sites;
                IoU from the same pooled counts. F1 at 0.5/0.7/0.8/0.95/0.99 is reported for information only.
  Sets        : paper16  = DLR's 16 test sites (run_testset.PAPER_SITES). Headline. LarsenC-2-1 is scored but reported apart.
                heldout  = labels/labelset_v4.csv split=='heldout', ai_label in {L,N}, shelves Nivlisen + Baudouin-W/E
                           (frozen 5 km blocks of labels/split_v1.json). AI labels, NOT human ground truth.
                unseen   = every Riiser-Larsen point of labelset_v4 (train/val/heldout), ai_label in {L,N}: whole-shelf
                           leave-out (the internal reviewer, Dec 6). No paper16 site is on Riiser, so nothing is double-counted.
                trusted  = labels/trusted_v2/points.csv label_noPL in {L,N} (headline variant of its RULES.md); "not ground
                           truth, saturated". Only points whose crop can be rebuilt locally are scored (see summary).
                Point sets are scored on the centre pixel of a 480x480 crop (p > 0.9; public rule baselines at their own 0/1).
  Comparison  : paired bootstrap of (arm - reference) F1. paper16: resample sites; point sets: resample 5 km blocks.
                20,000 resamples, seed 0. 95% percentile CI; Bonferroni 99.17% CI (= 1 - 0.05/6) reported too and used
                for the win rule when --n-arms > 1. Multi-seed arms: arm F1 = mean over seeds, CI of the mean difference.
  References  : DLR released (model_I090_4L_V29_11_E50.25-0.06.h5, Zenodo 17467230) and every public baseline with saved
                outputs (runs/2026-11-28_r2/baselines: moussavi2020, corr2022, stokes2019, ndwiice025, chudley2026; they lack
                Enderby x3, so pairs with them use their 13 paper sites).
  Drift guard : DLR released must reproduce paper16 F1 0.8811 within 0.0005 or the run ABORTS (exit 3).
  Frozen guard: sha256 of labels/split_v1.json (+ its .sha256), labels/trusted_v*/, the DLR test masks + xlsx and the DLR
                weights must match labels/frozen_v1.sha256 or the run ABORTS (exit 2).
  Gate        : non-inferior = EVERY seed's paper16 F1 >= DLR released paper16 F1.
                WIN = gate AND (arm - ref) CI lower bound > 0 against DLR and EVERY public baseline on paper16 AND on
                heldout AND on unseen. TTA is an inference trick and is always its own arm (never mixed into a fine-tune).

CLI:
  python -m l4a.harness cache  [--sets paper16,heldout,unseen,trusted]          # rebuild feature/band caches ($0, network)
  python -m l4a.harness freeze                                                    # write labels/frozen_v1.sha256 (once)
  python -m l4a.harness eval --name ARM --weights W.h5[,W2.h5] [--tta] [--sets ...] --out runs/YYYY-MM-DD_ARM/
  python -m l4a.harness compare runs/A runs/B [runs/C ...]                         # paired diffs from saved outputs (B.. minus A)
Outputs per run: per_site.jsonl, points.json, summary.json, command.txt (exact command + git hash). Resumable.
"""
import argparse, csv, glob, hashlib, json, os, resource, subprocess, sys, time

for _k in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

from . import ROOT, WEIGHTS

REF_F1 = 0.8811
DRIFT = 0.0005
B = 20000
SEED = 0
THR = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
MAIN = "thr0.9_oceanTrue"
LV = {"95": [2.5, 97.5], "99.17": [0.4167, 99.5833]}
PAPER_SITES = ["Abbott-1-1", "Enderby-1-1", "Enderby-1-2", "Enderby-1-3", "GeorgeVI-7-1", "Hull-1-1", "Hull-1-2",
               "LarsenC-1-1", "LarsenC-1-2", "Moscow-1-1", "Moscow-1-2", "Nivlisen-1-1", "Nivlisen-1-2",
               "Roi-1-1", "Roi-1-2", "Roi-1-3"]
EXTRA_SITES = ["LarsenC-2-1"]
SETS = ["paper16", "heldout", "unseen", "trusted"]
POINT_SETS = ["heldout", "unseen", "trusted"]
UNSEEN_SHELF = "Riiser"
LAB = os.path.join(ROOT, "data", "labels", "SGL-S2-train-test-data")
CACHE = os.path.join(ROOT, "data", "cache")
FROZEN_MANIFEST = os.path.join(ROOT, "labels", "frozen_v1.sha256")
BASELINE_DIR = os.path.join(ROOT, "runs", "2026-11-28_r2", "baselines")
BASELINES = ["moussavi2020", "corr2022", "stokes2019", "ndwiice025", "chudley2026"]
ENDERBY_SAFE_GLOB = os.path.join(ROOT, "data", "l2a_local", "S2A_MSIL2A_20170104T054712_N9999_R019_T39DVF_*.SAFE")
FLIPS = [(), (1,), (0,), (0, 1)]          # identity, horizontal (cols), vertical (rows), both


# ------------------------------------------------------------------ small helpers
def f1v(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, float) for v in (tp, fp, fn))
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), np.nan)


def scores(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return dict(f1=float(f1v(tp, fp, fn)), iou=float(tp / (tp + fp + fn)) if tp + fp + fn else float("nan"),
                precision=float(tp / (tp + fp)) if tp + fp else float("nan"),
                recall=float(tp / (tp + fn)) if tp + fn else float("nan"), **{k: int(c[k]) for k in ("tp", "fp", "fn")})


def verdict(c):
    return "better" if c[0] > 0 else ("worse" if c[1] < 0 else "no detectable difference")


def sha256(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def git_hash():
    try:
        h = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return h, bool(dirty)
    except Exception:
        return None, None


def peak_rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


# ------------------------------------------------------------------ frozen-file guard
def frozen_files():
    fs = [os.path.join(ROOT, "labels", "split_v1.json"), os.path.join(ROOT, "labels", "split_v1.json.sha256")]
    for d in sorted(glob.glob(os.path.join(ROOT, "labels", "trusted_v*"))):
        fs += sorted(glob.glob(os.path.join(d, "*")))
    fs += sorted(glob.glob(os.path.join(LAB, "test", "*.tif"))) + [os.path.join(LAB, "Train-Test-Data-Sentinel-2-IDs.xlsx")]
    fs.append(WEIGHTS)
    return fs


def freeze():
    if os.path.exists(FROZEN_MANIFEST):
        sys.exit(f"{FROZEN_MANIFEST} exists; frozen files are read-only (delete it only with the internal reviewer's OK)")
    fs = frozen_files()
    miss = [f for f in fs if not os.path.exists(f)]
    if miss:
        sys.exit(f"cannot freeze, missing: {miss}")
    with open(FROZEN_MANIFEST, "w") as o:
        for f in fs:
            o.write(f"{sha256(f)}  {os.path.relpath(f, ROOT)}\n")
    print("wrote", FROZEN_MANIFEST, len(fs), "files")


def guard():
    """Abort (exit 2) if any frozen file changed or is missing. Returns the manifest sha256."""
    if not os.path.exists(FROZEN_MANIFEST):
        print("ABORT: no frozen manifest (run `python -m l4a.harness freeze` once)", file=sys.stderr); sys.exit(2)
    bad = []
    want = {}
    for l in open(FROZEN_MANIFEST):
        h, p = l.rstrip("\n").split("  ", 1)
        want[p] = h
        f = os.path.join(ROOT, p)
        if not os.path.exists(f) or sha256(f) != h:
            bad.append(p)
    new = [os.path.relpath(f, ROOT) for f in frozen_files() if os.path.relpath(f, ROOT) not in want]
    sv = open(os.path.join(ROOT, "labels", "split_v1.json.sha256")).read().split()[0]
    if sha256(os.path.join(ROOT, "labels", "split_v1.json")) != sv:
        bad.append("labels/split_v1.json (vs split_v1.json.sha256)")
    if bad or new:
        print(f"ABORT: frozen files changed/missing {bad} / unexpected new {new}", file=sys.stderr); sys.exit(2)
    return sha256(FROZEN_MANIFEST)


# ------------------------------------------------------------------ test sets
def test_rows():
    import openpyxl
    wb = openpyxl.load_workbook(os.path.join(LAB, "Train-Test-Data-Sentinel-2-IDs.xlsx"), read_only=True)
    rows = [r for r in list(wb["Testing"].iter_rows(values_only=True))[1:] if r[0]]
    return [dict(region=r[0], scene=r[1], site=r[2], date=str(r[3])[:10], scene_id=r[6]) for r in rows]


def label_file(site):
    return glob.glob(os.path.join(LAB, "test", f"{site}_groundtruth*.tif"))[0]


def point_rows(name):
    """Rows of a point set: dict(pid, label 'L'/'N', block, aoi, ...). Fixed by the docstring rules."""
    if name in ("heldout", "unseen"):
        rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v4.csv"))))
        if name == "heldout":
            sel = [r for r in rows if r["split"] == "heldout" and r["aoi"] != UNSEEN_SHELF]
        else:
            sel = [r for r in rows if r["aoi"] == UNSEEN_SHELF and r["split"] in ("train", "val", "heldout")]
        return [dict(pid=r["pid"], label=r["ai_label"], block=r["block"], aoi=r["aoi"]) for r in sel
                if r["ai_label"] in ("L", "N")]
    if name == "trusted":
        rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "trusted_v2", "points.csv"))))
        return [dict(pid=r["pid"], label=r["label_noPL"], block=r["block"], aoi=r["aoi"], source=r["source"]) for r in rows
                if r["label_noPL"] in ("L", "N")]
    raise ValueError(name)


# ------------------------------------------------------------------ caches ($0, account-free, resumable)
def _test_cache_path(site):
    return os.path.join(CACHE, "test", f"{site}.npz")


def build_test_cache(rows=None, margin=480):
    import rasterio
    from . import preprocess, stac
    from .local import safe_item
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_testset import find_item
    os.makedirs(os.path.join(CACHE, "test"), exist_ok=True)
    log = open(os.path.join(CACHE, "test_log.jsonl"), "a")
    items = {}
    for r in rows or test_rows():
        site = r["site"]
        f = _test_cache_path(site)
        if os.path.exists(f):
            continue
        t0 = time.time(); rec = dict(site=site)
        try:
            with rasterio.open(label_file(site)) as L:
                lb = tuple(L.bounds)
            if site.startswith("Enderby"):
                safes = sorted(glob.glob(ENDERBY_SAFE_GLOB))
                if not safes:
                    raise RuntimeError("no local Sen2Cor Enderby L2A (README 'Reproduce Step 1')")
                it = safe_item(safes[-1])
            else:
                if r["scene_id"] not in items:
                    items[r["scene_id"]] = find_item(r["scene_id"])
                it = items[r["scene_id"]]
            if it is None:
                raise RuntimeError("no account-free L2A item")
            dn, tr, crs = preprocess.read_dn(it, lb, "EPSG:3031", margin)
            refl, off, why = preprocess.to_reflectance(dn, it)
            del dn
            nod = np.isnan(refl["green"])
            feat = preprocess.features(refl)
            bands = np.stack([refl[k] for k in stac.BANDS], -1).astype("float16")
            del refl
            meta = dict(id=it["id"], _source=it["_source"], properties={k: it["properties"].get(k) for k in
                        ("s2:processing_baseline", "s2:product_uri")})
            tmp = f + ".tmp.npz"
            np.savez_compressed(tmp, feat=feat.astype("float32"), bands=bands, nod=nod, tr=np.array(tuple(tr)[:6]),
                                crs=str(crs), item=json.dumps(meta), off=off, why=why)
            os.replace(tmp, f)
            rec.update(item=it["id"], source=it["_source"], baseline=it["properties"].get("s2:processing_baseline"),
                       offset=off, offset_reason=why, shape=list(feat.shape))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)


def build_point_cache(pids=None):
    """480x480 crops (raw 4 features float16 + 6 bands float16) centred on each label point, on the first map tile with
    data at the point (same item choice as scripts/ft_cache.py stage_points, round 1)."""
    import rasterio
    from rasterio.warp import transform as wtransform
    from . import preprocess, stac
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from ft_cache import crop_at, map_items, in_bbox
    D = os.path.join(CACHE, "points"); os.makedirs(D, exist_ok=True)
    log = open(os.path.join(CACHE, "points_log.jsonl"), "a")
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v4.csv")))
            if r["split"] in ("train", "val", "heldout") and (pids is None or r["pid"] in pids)]
    items = {}
    for k, r in enumerate(rows):
        f = os.path.join(D, r["pid"] + ".npz")
        if os.path.exists(f):
            continue
        t0 = time.time(); rec = dict(pid=r["pid"])
        try:
            ids, how = map_items(r)
            x, y = float(r["x3031"]), float(r["y3031"]); lon, lat = float(r["lon"]), float(r["lat"])
            got = None
            for iid in ids:
                if iid not in items:
                    items[iid] = stac.es_item(iid)
                it = items[iid]
                if not in_bbox(it, lon, lat):
                    continue
                try:
                    dn, tr, crs = preprocess.read_dn(it, (x - 2600, y - 2600, x + 2600, y + 2600), "EPSG:3031", 0)
                except rasterio.errors.WindowError:
                    continue
                (ux,), (uy,) = wtransform("EPSG:3031", crs, [x], [y])
                rr, cc = rasterio.transform.rowcol(tr, ux, uy)
                if not (0 <= rr < dn["green"].shape[0] and 0 <= cc < dn["green"].shape[1]) or dn["green"][rr, cc] == 0:
                    continue
                refl, off, why = preprocess.to_reflectance(dn, it)
                feat = crop_at(preprocess.features(refl), rr, cc)
                bands = crop_at(np.stack([refl[q] for q in stac.BANDS], -1), rr, cc)
                got = (iid, off, why); break
            if got is None:
                raise RuntimeError(f"no tile with data at point ({how}: {len(ids)} items)")
            np.savez_compressed(f, feat=feat.astype("float16"), bands=bands.astype("float16"), off=got[1])
            rec.update(item=got[0], offset=got[1], items_from=how, nan_frac=round(float(np.isnan(feat[..., 0]).mean()), 4))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if k % 25 == 0 or "error" in rec:
            print(k, len(rows), json.dumps(rec), flush=True)


# ------------------------------------------------------------------ predictors
class KerasPredictor:
    """DLR UNetS2 architecture + a Keras .h5 weights file (released or fine-tuned)."""
    def __init__(self, weights):
        import tensorflow as tf
        n = int(os.environ.get("OMP_NUM_THREADS", "4"))
        try:
            tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass
        from . import model
        model._model = None
        self.mdl = model.load(weights)
        self.weights = weights

    def tiles(self, t):
        """t: (N, 480, 480, 4) NORMALISED features -> (N, 480, 480) probability."""
        from .model import _run
        return _run(self.mdl, t, 4)


def load_predictor(weights, backend="keras"):
    if backend == "keras":
        return KerasPredictor(weights)
    mod, fn = backend.split(":")            # e.g. l4a.terramind_arm:load  -> object with .tiles(feat_norm, bands=...)
    import importlib
    return getattr(importlib.import_module(mod), fn)(weights)


def _flip(a, ax):
    return np.flip(a, ax) if ax else a


def predict_site(pred, feat, bands=None, tta=False, tta_mode="image"):
    """Full-window probability, tiled 480/100 exactly as upstream (model.predict_prob). tta: mean over 4 dihedral flips.
    tta_mode 'image' flips the whole window before tiling; 'tile' flips each 480 tile."""
    from .model import predict_prob

    class _M:   # adapter so model.predict_prob drives any predictor through its fixed-shape loop
        def __init__(s, flips): s.flips = flips
        def __call__(s, t):
            return np.mean([_flip(pred.tiles(np.ascontiguousarray(_flip(t, tuple(a + 1 for a in fl)))),
                                  tuple(a + 1 for a in fl)) for fl in s.flips], 0)
    if getattr(pred, "needs_bands", False):
        return pred.predict_window(feat, bands, tta=tta)
    if not tta:
        return predict_prob(feat, mdl=_M([()]))[0]
    if tta_mode == "tile":
        return predict_prob(feat, mdl=_M(FLIPS))[0]
    acc = None
    for fl in FLIPS:
        p = _flip(predict_prob(np.ascontiguousarray(_flip(feat, fl)), mdl=_M([()]))[0], fl)
        acc = p.astype("float64") if acc is None else acc + p
    return (acc / len(FLIPS)).astype("float32")


def predict_points(pred, crops, bands=None, tta=False):
    """crops (N, 480, 480, 4) raw features -> centre-pixel probability (N,)."""
    from .preprocess import normalize
    if getattr(pred, "needs_bands", False):
        return pred.predict_points(crops, bands, tta=tta)
    x = np.stack([normalize(c.astype("float32")) for c in crops])
    fl = FLIPS if tta else [()]
    p = np.mean([_flip(pred.tiles(np.ascontiguousarray(_flip(x, tuple(a + 1 for a in f)))), tuple(a + 1 for a in f))
                 for f in fl], 0)
    return p[:, 240, 240]


# ------------------------------------------------------------------ eval
def site_counts_for(prob, nod, tr, crs, site, ocean):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from . import masks, metrics
    with rasterio.open(label_file(site)) as L:
        lab = L.read(1); ltr = L.transform; lcrs = L.crs
    out = {}
    for thr in THR:
        for use_ocean in (False, True):
            excl = (nod | ocean) if use_ocean else nod
            c = masks.classify(prob, thr, excl)
            p = np.zeros(lab.shape, c.dtype)
            reproject(c, p, src_transform=tr, src_crs=crs, dst_transform=ltr, dst_crs=lcrs, resampling=Resampling.nearest)
            out[f"thr{thr}_ocean{use_ocean}"] = metrics.confusion(p == 1, lab)
    return out


def ocean_mask(site, shape, tr, crs):
    from . import masks
    f = os.path.join(CACHE, "test", f"{site}_ocean.npz")
    if os.path.exists(f):
        o = np.load(f)["ocean"]
        if o.shape == tuple(shape):
            return o
    o = masks.ocean_buffer(shape, tr, crs)
    np.savez_compressed(f, ocean=o)
    return o


def read_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def run_eval(a):
    import rasterio
    t_start = time.time()
    frozen = guard()
    out = a.out.rstrip("/")
    os.makedirs(out, exist_ok=True)
    weights = [w for w in a.weights.split(",") if w]
    sets = a.sets.split(",")
    gh, dirty = git_hash()
    cmd = " ".join([os.path.basename(sys.executable), "-m", "l4a.harness"] + sys.argv[1:])
    with open(os.path.join(out, "command.txt"), "a") as o:
        o.write(f"{time.strftime('%F %T %Z')}  git {gh}{' (dirty)' if dirty else ''}\n{cmd}\n")
    wsha = [sha256(w) for w in weights]
    is_dlr_ref = (not a.tta) and len(weights) == 1 and wsha[0] == sha256(WEIGHTS) and a.backend == "keras"
    preds = {}
    def P(k):
        if k not in preds:
            preds.clear(); preds[k] = load_predictor(weights[k], a.backend)
        return preds[k]
    # ---- test sites (paper16 + LarsenC-2-1), resumable per (seed, site)
    psf = os.path.join(out, "per_site.jsonl")
    if "paper16" in sets:
        done = {(r["seed"], r["site"]) for r in read_jsonl(psf) if "counts" in r}
        rows = [r for r in test_rows() if r["site"] in PAPER_SITES + EXTRA_SITES]
        for k in range(len(weights)):
            for r in rows:
                s = r["site"]
                if (k, s) in done:
                    continue
                t0 = time.time(); rec = dict(seed=k, site=s, set="paper16" if s in PAPER_SITES else "extra",
                                             weights=os.path.relpath(os.path.abspath(weights[k]), ROOT), tta=a.tta,
                                             tta_mode=a.tta_mode if a.tta else None)
                try:
                    f = _test_cache_path(s)
                    if not os.path.exists(f):
                        raise RuntimeError("feature cache missing: run `python -m l4a.harness cache` first")
                    z = np.load(f, allow_pickle=False)
                    feat = z["feat"]; nod = z["nod"]; tr = rasterio.Affine(*z["tr"]); crs = rasterio.crs.CRS.from_string(str(z["crs"]))
                    bands = z["bands"] if getattr(P(k), "needs_bands", False) else None
                    prob = predict_site(P(k), feat, bands, a.tta, a.tta_mode)
                    del feat, bands
                    oc = ocean_mask(s, prob.shape, tr, crs)
                    rec["counts"] = site_counts_for(prob, nod, tr, crs, s, oc)
                    rec["item_id"] = json.loads(str(z["item"]))["id"]
                    rec["f1_090_ocean"] = round(scores(rec["counts"][MAIN])["f1"], 4)
                    if a.save_prob:
                        np.savez_compressed(os.path.join(out, f"{s}_seed{k}_prob.npz"), prob=prob.astype("float16"))
                    del prob
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t0, 1); rec["peak_rss_gb"] = peak_rss_gb()
                with open(psf, "a") as o:
                    o.write(json.dumps(rec) + "\n")
                print(json.dumps({q: v for q, v in rec.items() if q != "counts"}), flush=True)
    # ---- point sets, resumable per seed (points.json rewritten after every batch)
    ptf = os.path.join(out, "points.json")
    pts = json.load(open(ptf)) if os.path.exists(ptf) else dict(prob={}, missing={})
    want = sorted({r["pid"] for n in sets if n in POINT_SETS for r in point_rows(n)})
    if want:
        for k in range(len(weights)):
            got = pts["prob"].setdefault(str(k), {})
            todo = [p for p in want if p not in got]
            have = [p for p in todo if os.path.exists(os.path.join(CACHE, "points", p + ".npz"))]
            pts["missing"][str(k)] = sorted(set(todo) - set(have))
            for i in range(0, len(have), 16):
                b = have[i:i + 16]
                Z = [np.load(os.path.join(CACHE, "points", p + ".npz")) for p in b]
                crops = np.stack([z["feat"] for z in Z])
                bands = np.stack([z["bands"] for z in Z]) if getattr(P(k), "needs_bands", False) else None
                pr = predict_points(P(k), crops, bands, a.tta)
                for p, v in zip(b, pr):
                    got[p] = round(float(v), 5)
                pts.update(weights=[os.path.relpath(os.path.abspath(w), ROOT) for w in weights], tta=a.tta)
                json.dump(pts, open(ptf + ".tmp", "w")); os.replace(ptf + ".tmp", ptf)
        json.dump(pts, open(ptf + ".tmp", "w")); os.replace(ptf + ".tmp", ptf)
    preds.clear()
    summ = summarize(out, a.name, sets, ref_run=None if is_dlr_ref else a.ref, n_arms=a.n_arms, is_ref=is_dlr_ref)
    summ.update(command=cmd, git=gh, git_dirty_at_run=dirty, frozen_manifest_sha256=frozen, weights_sha256=wsha,
                tta=a.tta, tta_mode=a.tta_mode if a.tta else None, backend=a.backend,
                wall_sec=round(time.time() - t_start, 1), peak_rss_gb_self=peak_rss_gb())
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(dict(name=a.name, verdict=summ["gate"]["verdict"], paper16=summ["sets"].get("paper16", {}).get("f1"),
                          abort=summ.get("abort")), indent=1))
    if summ.get("abort"):
        sys.exit(3)


# ------------------------------------------------------------------ scoring from saved outputs
def load_run(run):
    """-> dict(sites={seed: {site: counts}}, points={seed: {pid: prob}}, summary)"""
    sites = {}
    for r in read_jsonl(os.path.join(run, "per_site.jsonl")):
        if "counts" in r:
            sites.setdefault(r["seed"], {})[r["site"]] = r["counts"]
    p = os.path.join(run, "points.json")
    pts = {int(k): v for k, v in json.load(open(p))["prob"].items()} if os.path.exists(p) else {}
    return dict(sites=sites, points=pts)


def load_baseline(name):
    sites = {}
    for r in read_jsonl(os.path.join(BASELINE_DIR, name, "per_site.jsonl")):
        if "counts" in r:
            sites[r["site"]] = r["counts"]
    p = os.path.join(BASELINE_DIR, f"points_{name}.json")
    pts = json.load(open(p))["prob"] if os.path.exists(p) else {}
    return dict(sites={0: sites}, points={0: pts}, thr=0.5)


def pooled_set(cnts, sites, key=MAIN):
    t = {q: sum(cnts[s][key][q] for s in sites) for q in ("tp", "fp", "fn", "tn")}
    return scores(t)


def paired_sites(cands, ref, seed=SEED):
    """cands: list (seeds) of {site: counts}; ref: {site: counts}. Site bootstrap of mean(cand) - ref pooled F1."""
    sites = [s for s in PAPER_SITES if s in ref and all(s in c for c in cands)]
    arr = lambda c: np.array([[c[s][MAIN]["tp"], c[s][MAIN]["fp"], c[s][MAIN]["fn"]] for s in sites], float)
    A = arr(ref); X = [arr(c) for c in cands]; S = len(sites)
    I = np.random.default_rng(seed).integers(0, S, (B, S))
    fa = f1v(*A[I].sum(1).T)
    D = np.stack([f1v(*x[I].sum(1).T) - fa for x in X], 1)
    ok = np.isfinite(D).all(1); m = D[ok].mean(1)
    cis = {k: np.percentile(m, v).round(4).tolist() for k, v in LV.items()}
    fs = [float(f1v(*x.sum(0))) for x in X]; fr = float(f1v(*A.sum(0)))
    return dict(n_units=S, unit="site", missing=[s for s in PAPER_SITES if s not in sites], ref_f1=round(fr, 4),
                cand_f1=round(float(np.mean(fs)), 4), cand_f1_each=[round(f, 4) for f in fs],
                diff=round(float(np.mean(fs)) - fr, 4), ci=cis, verdict95=verdict(cis["95"]), verdict99=verdict(cis["99.17"]))


def point_counts(rows, prob, thr):
    y = np.array([r["label"] == "L" for r in rows]); q = np.array([prob[r["pid"]] > thr for r in rows])
    return dict(tp=int((y & q).sum()), fp=int((~y & q).sum()), fn=int((y & ~q).sum()), tn=int((~y & ~q).sum()))


def paired_points(rows, cands, ref, cthr=0.9, rthr=0.9, seed=SEED):
    """5 km block bootstrap. cands: list of {pid: prob}; ref: {pid: prob}; rows restricted to pids present in all."""
    rows = [r for r in rows if r["pid"] in ref and all(r["pid"] in c for c in cands)]
    if not rows:
        return dict(n_units=0, skipped="no common points")
    ub = sorted({r["block"] for r in rows}); bi = np.array([ub.index(r["block"]) for r in rows]); nb = len(ub)
    y = np.array([r["label"] == "L" for r in rows])
    def cnt(P, thr):
        q = np.array([P[r["pid"]] > thr for r in rows])
        return np.array([[(y & q)[bi == b].sum(), (~y & q)[bi == b].sum(), (y & ~q)[bi == b].sum()] for b in range(nb)], float)
    A = cnt(ref, rthr); X = [cnt(c, cthr) for c in cands]
    I = np.random.default_rng(seed).integers(0, nb, (B, nb))
    fa = f1v(*A[I].sum(1).T); D = np.stack([f1v(*x[I].sum(1).T) - fa for x in X], 1)
    ok = np.isfinite(D).all(1); m = D[ok].mean(1)
    cis = {k: np.percentile(m, v).round(4).tolist() for k, v in LV.items()}
    fs = [float(f1v(*x.sum(0))) for x in X]; fr = float(f1v(*A.sum(0)))
    return dict(n_units=nb, unit="5km block", n_points=len(rows), n_lake=int(y.sum()), ref_f1=round(fr, 4),
                cand_f1=round(float(np.mean(fs)), 4), cand_f1_each=[round(f, 4) for f in fs], diff=round(float(np.mean(fs)) - fr, 4),
                ci=cis, n_boot_valid=int(ok.sum()), verdict95=verdict(cis["95"]), verdict99=verdict(cis["99.17"]))


def describe_run(R, sets):
    """Absolute scores per set (seed mean of F1; per-seed numbers; pooled IoU; info thresholds)."""
    res = {}
    seeds = sorted(R["sites"]) or sorted(R["points"])
    if "paper16" in sets and R["sites"]:
        per = []
        for k in seeds:
            c = R["sites"][k]
            have = [s for s in PAPER_SITES if s in c]
            d = dict(n_sites=len(have), missing=[s for s in PAPER_SITES if s not in c], **pooled_set(c, have))
            d["f1_other_thresholds_info"] = {f"{t}": round(pooled_set(c, have, f"thr{t}_oceanTrue")["f1"], 4) for t in THR}
            d["f1_090_no_ocean_mask_info"] = round(pooled_set(c, have, "thr0.9_oceanFalse")["f1"], 4)
            d["per_site_f1"] = {s: round(scores(c[s][MAIN])["f1"], 4) for s in have}
            d["larsenC21_f1_info"] = round(scores(c["LarsenC-2-1"][MAIN])["f1"], 4) if "LarsenC-2-1" in c else None
            per.append(d)
        res["paper16"] = dict(f1=round(float(np.mean([d["f1"] for d in per])), 4),
                              iou=round(float(np.mean([d["iou"] for d in per])), 4), seeds=per)
    for n in POINT_SETS:
        if n not in sets or not R["points"]:
            continue
        rows = point_rows(n)
        per = []
        for k in seeds:
            P = R["points"].get(k, {})
            rr = [r for r in rows if r["pid"] in P]
            c = point_counts(rr, P, 0.9)
            per.append(dict(n_points=len(rr), n_points_in_set=len(rows), n_lake=sum(r["label"] == "L" for r in rr),
                            n_blocks=len({r["block"] for r in rr}), **scores(c)))
        res[n] = dict(f1=round(float(np.mean([d["f1"] for d in per])), 4), iou=round(float(np.mean([d["iou"] for d in per])), 4),
                      seeds=per, labels="AI labels (not human ground truth)" if n != "trusted" else
                      "trusted v2 label_noPL (multi-source votes, not ground truth, saturated)")
        if per and per[0]["n_points"] < per[0]["n_points_in_set"]:
            res[n]["LIMIT"] = (f"scored on {per[0]['n_points']} of {per[0]['n_points_in_set']} labelled points: the others have no "
                               "locally rebuildable crop" + (" (trusted-v2 'v2new' candidates: coordinates only in the Drive "
                               "archive lakes-runs-c, deliberately not restored)" if n == "trusted" else ""))
    return res


def latest_ref_run():
    c = sorted(d for d in glob.glob(os.path.join(ROOT, "runs", "*_DLR_released")) if os.path.exists(os.path.join(d, "summary.json")))
    return c[-1] if c else None


def summarize(out, name, sets, ref_run=None, n_arms=1, is_ref=False):
    R = load_run(out)
    summ = dict(name=name, run=os.path.relpath(out, ROOT), declared=__doc__.split("CLI:")[0].strip(), sets=describe_run(R, sets))
    if is_ref:
        f = summ["sets"].get("paper16", {}).get("f1")
        drift = None if f is None else round(abs(f - REF_F1), 4)
        summ["reference_check"] = dict(expected=REF_F1, got=f, max_drift=DRIFT, ok=bool(f is not None and abs(f - REF_F1) <= DRIFT))
        if not summ["reference_check"]["ok"]:
            summ["abort"] = f"DLR released paper16 F1 {f} drifts {drift} > {DRIFT} from {REF_F1}"
        Ref = R
    else:
        ref_run = ref_run or latest_ref_run()
        if not ref_run:
            summ["abort"] = "no reproduced DLR_released reference run (run eval --name DLR_released first)"
            summ["gate"] = dict(verdict="ABORT"); return summ
        rs = json.load(open(os.path.join(ref_run, "summary.json")))
        summ["reference_run"] = os.path.relpath(ref_run, ROOT)
        summ["reference_check"] = rs.get("reference_check")
        if not (rs.get("reference_check") or {}).get("ok"):
            summ["abort"] = f"reference run {ref_run} did not reproduce {REF_F1}"
        Ref = load_run(ref_run)
    refs = {"DLR_released": Ref}
    for b in BASELINES:
        refs[b] = load_baseline(b)
    seeds = sorted(R["sites"]) or sorted(R["points"])
    vs = {}
    for rn, X in refs.items():
        if rn == "DLR_released" and is_ref:
            continue
        v = {}
        if "paper16" in sets and R["sites"] and X["sites"]:
            v["paper16"] = paired_sites([R["sites"][k] for k in seeds], X["sites"][0])
        for n in POINT_SETS:
            if n in sets and R["points"] and X["points"].get(0):
                v[n] = paired_points(point_rows(n), [R["points"][k] for k in seeds], X["points"][0],
                                     rthr=X.get("thr", 0.9))
        vs[rn] = v
    summ["vs"] = vs
    lvl = "verdict95" if n_arms <= 1 else "verdict99"
    if is_ref:
        summ["gate"] = dict(verdict="REFERENCE (DLR released; gate applies to candidates)")
    else:
        g16 = summ["sets"].get("paper16", {})
        ref_f1 = (rs.get("sets", {}).get("paper16", {}) or {}).get("f1")
        each = [dict(seed=k, f1=d["f1"], noninferior=bool(ref_f1 is not None and d["f1"] >= ref_f1)) for k, d in enumerate(g16.get("seeds", []))]
        nonin = bool(each) and all(e["noninferior"] for e in each)
        need = ["paper16", "heldout", "unseen"]
        missing = {rn: [n for n in need if n not in v or "ci" not in v[n]] for rn, v in vs.items()}
        win_parts = {rn: {n: v[n][lvl] for n in need if n in v and "ci" in v[n]} for rn, v in vs.items()}
        win = nonin and all(not m for m in missing.values()) and all(x == "better" for p in win_parts.values() for x in p.values())
        summ["gate"] = dict(rule="non-inferior: every seed paper16 F1 >= DLR released; WIN: CI>0 vs DLR and every public baseline "
                                 "on paper16 AND heldout AND unseen", ci_level_for_win="95%" if n_arms <= 1 else "Bonferroni 99.17%",
                            n_arms=n_arms, dlr_paper16_f1=ref_f1, seeds=each, noninferior_all_seeds=nonin,
                            verdicts=win_parts, sets_missing=missing, win=bool(win),
                            verdict=("WIN" if win else ("NON-INFERIOR, NO WIN" if nonin else "FAIL (inferior on paper16)")))
    if summ.get("abort"):
        summ["gate"]["verdict"] = "ABORT: " + summ["abort"]
    return summ


def run_compare(a):
    runs = [r.rstrip("/") for r in a.runs]
    A = load_run(runs[0]); res = dict(reference=runs[0], candidates={}, bootstrap=B, seed=SEED,
                                      note="diff = candidate - reference; Bonferroni 99.17% CI for multi-arm families")
    for r in runs[1:]:
        X = load_run(r); seeds = sorted(X["sites"]) or sorted(X["points"]); o = {}
        if X["sites"] and A["sites"]:
            o["paper16"] = paired_sites([X["sites"][k] for k in seeds], A["sites"][min(A["sites"])])
        for n in POINT_SETS:
            if X["points"] and A["points"]:
                o[n] = paired_points(point_rows(n), [X["points"][k] for k in seeds], A["points"][min(A["points"])])
        res["candidates"][r] = o
    s = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l4a.harness", description=__doc__.split("CLI:")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--name", required=True); e.add_argument("--weights", default=WEIGHTS)
    e.add_argument("--tta", action="store_true"); e.add_argument("--tta-mode", default="image", choices=["image", "tile"])
    e.add_argument("--sets", default="paper16,heldout,unseen,trusted"); e.add_argument("--out", required=True)
    e.add_argument("--ref", help="reproduced DLR_released run folder (default: newest runs/*_DLR_released)")
    e.add_argument("--n-arms", type=int, default=1, help=">1 -> Bonferroni 99.17%% CI for the win rule")
    e.add_argument("--backend", default="keras", help="keras, or module:factory for other models")
    e.add_argument("--save-prob", action="store_true")
    c = sp.add_parser("compare"); c.add_argument("runs", nargs="+"); c.add_argument("--out")
    k = sp.add_parser("cache"); k.add_argument("--sets", default="paper16,heldout,unseen,trusted"); k.add_argument("--pids")
    sp.add_parser("freeze")
    m = sp.add_parser("summary", help="recompute summary.json of a run from its saved outputs (keeps run metadata)")
    m.add_argument("run"); m.add_argument("--ref"); m.add_argument("--n-arms", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        run_eval(a)
    elif a.cmd == "compare":
        run_compare(a)
    elif a.cmd == "freeze":
        freeze()
    elif a.cmd == "summary":
        f = os.path.join(a.run, "summary.json"); old = json.load(open(f))
        new = summarize(a.run.rstrip("/"), old["name"], list(old["sets"]), ref_run=a.ref, n_arms=a.n_arms,
                        is_ref=old.get("gate", {}).get("verdict", "").startswith("REFERENCE"))
        for k in ("command", "git", "git_dirty_at_run", "frozen_manifest_sha256", "weights_sha256", "tta", "tta_mode", "backend",
                  "wall_sec", "peak_rss_gb_self"):
            if k in old: new[k] = old[k]
        new["resummarized"] = time.strftime("%F %T %Z")
        json.dump(new, open(f, "w"), indent=1); print(new["gate"]["verdict"])
    elif a.cmd == "cache":
        sets = a.sets.split(",")
        if "paper16" in sets:
            build_test_cache([r for r in test_rows() if r["site"] in PAPER_SITES + EXTRA_SITES])
        pids = set(a.pids.split(",")) if a.pids else {r["pid"] for n in sets if n in POINT_SETS for r in point_rows(n)}
        if pids:
            build_point_cache(pids)


if __name__ == "__main__":
    main()
