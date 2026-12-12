"""Independent re-computation of compare_r3.json (different code path, loops instead of vectorised bootstrap, RNG 777, 5000 resamples).
Checks (a) A arm counts == the stored round-1 testset_A counts for every site, (b) point F1s from the raw points json + labelset_v2
labels, (c) pooled paper F1s from raw per-site counts, (d) calibration thresholds, (e) every paired difference + bootstrap CIs
(point estimates must match exactly; CI bounds within 0.006; verdict flips are listed), (f) optional: run_testset.py seed0 counts == arm s0.
Usage: python scripts/verify_r3.py --compare runs/2026-11-28_r3/compare_r3.json --out runs/2026-11-28_r3/verify_r3.json"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); R1 = f"{ROOT}/runs/2026-11-28_ft"; R2 = f"{ROOT}/runs/2026-11-28_r2"; R3 = f"{ROOT}/runs/2026-11-28_r3"
PAPER = None
ap = argparse.ArgumentParser(); ap.add_argument("--compare", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=5000); a = ap.parse_args()
cmp = json.load(open(a.compare)); checks = []; flips = []
def chk(name, ok, detail=""): checks.append(dict(name=name, ok=bool(ok), detail=str(detail)[:200]))
def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
def load(p, key):
    d = {}
    for l in open(p):
        r = json.loads(l)
        if "counts" in r: d[r["site"]] = (r["counts"][key]["tp"], r["counts"][key]["fp"], r["counts"][key]["fn"])
    return d
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/src")
from run_testset import PAPER_SITES  # noqa  (site list only)
rows = list(csv.DictReader(open(f"{ROOT}/labels/labelset_v2.csv"))); r4 = {r["pid"]: r for r in csv.DictReader(open(f"{ROOT}/labels/labelset_v4.csv"))}
# (a) A arm == stored testset_A
A_new = {t: load(f"{R3}/arms/A/per_site.jsonl", f"thr0.9_ocean{t}") for t in (True, False)}; A_old = {t: load(f"{R1}/testset_A/per_site.jsonl", f"thr0.9_ocean{t}") for t in (True, False)}
chk("A arm counts identical to stored DLR testset_A (17 sites x 2 ocean modes)", all(A_new[t][s] == A_old[t][s] for t in (True, False) for s in A_old[t]) and len(A_new[True]) == len(A_old[True]), len(A_new[True]))
# held-out labels unchanged between v2 and v4
chk("held-out ai_label/block identical in labelset_v2 and v4", all(r4[r["pid"]]["ai_label"] == r["ai_label"] and r4[r["pid"]]["block"] == r["block"] and r4[r["pid"]]["split"] == r["split"] for r in rows if r["split"] == "heldout"))
tv_v4 = {p: r["v4_label"] for p, r in r4.items() if r["split"] in ("train", "val")}
chk("no held-out point has a v4 label", all(r4[r["pid"]]["v4_label"] == "" for r in rows if r["split"] == "heldout"))
# points
pj = lambda p: json.load(open(p))["prob"]
pA = pj(f"{R1}/points_A.json"); ps = [pj(f"{R3}/points_seed{k}.json") for k in range(3)]
pids = [p for p in pA if all(p in q for q in ps)]
P = {"A": pA, **{f"s{k}": ps[k] for k in range(3)}}
P["ens3"] = {p: (ps[0][p] + ps[1][p] + ps[2][p]) / 3 for p in pids}; P["dlrens"] = {p: 0.5 * pA[p] + 0.5 * P["ens3"][p] for p in pids}
# (d) calibration
for arm in ("A", "ens3", "dlrens"):
    best, bv = None, -1
    for t in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        tp = fp = fn = 0
        for p in pids:
            if p in tv_v4 and tv_v4[p] in ("L", "N", "S"):
                y = tv_v4[p] == "L"; q = P[arm][p] > t; tp += y and q; fp += (not y) and q; fn += y and not q
        v = f1(tp, fp, fn)
        if v > bv + 1e-12 or (abs(v - bv) <= 1e-12 and abs(t - 0.9) < abs(best - 0.9)): best, bv = t, v
    chk(f"calibrated threshold {arm} = {cmp['calibration'][arm]['thr']}", abs(best - cmp["calibration"][arm]["thr"]) < 1e-9, f"independent {best}")
# data for references
refs_files = {"DLR_released": (f"{R1}/testset_A/per_site.jsonl", f"{R1}/points_A.json")}
for m in ("moussavi2020", "corr2022", "stokes2019", "ndwiice025", "chudley2026"): refs_files[m] = (f"{R2}/baselines/{m}/per_site.jsonl", f"{R2}/baselines/points_{m}.json")
RC = {k: load(v[0], "thr0.9_oceanTrue") for k, v in refs_files.items()}; RP = {k: pj(v[1]) for k, v in refs_files.items()}
ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in RP[k] for k in RP) and r["pid"] in pA]
chk("held-out n matches", len(ho) == cmp["n_heldout"], f"{len(ho)} vs {cmp['n_heldout']}")
blocks = sorted({r["block"] for r in ho}); idx = {b: [i for i, r in enumerate(ho) if r["block"] == b] for b in blocks}; y = np.array([r["ai_label"] == "L" for r in ho])
def hf1(pred, ii): 
    ii = np.array(ii); return f1(int((y[ii] & pred[ii]).sum()), int((~y[ii] & pred[ii]).sum()), int((y[ii] & ~pred[ii]).sum()))
mem_pred = lambda arm, t: np.array([P[arm][r["pid"]] > t for r in ho])
rng = np.random.default_rng(777)
def boot_sites(candc, refc, sites):
    S = len(sites); out = []
    for _ in range(a.B):
        i = rng.integers(0, S, S); sa = sum(np.array(refc[sites[j]]) for j in i); d = []
        for c in candc: sc = sum(np.array(c[sites[j]]) for j in i); d.append(f1(*sc) - f1(*sa))
        out.append(np.mean(d))
    out = np.array(out); return out[np.isfinite(out)]
def boot_pts(candp, refp):
    nb = len(blocks); out = []
    for _ in range(a.B):
        i = np.concatenate([idx[blocks[j]] for j in rng.integers(0, nb, nb)]); out.append(np.mean([hf1(p, i) - hf1(refp, i) for p in candp]))
    out = np.array(out); return out[np.isfinite(out)]
nmax = 0
for cn, o in cmp["candidates"].items():
    cc = [load(f"{R3}/arms/{m}/per_site.jsonl", f"thr{t:g}_oceanTrue") for m, t in o["members"]]; pp = [mem_pred(m, t) for m, t in o["members"]]
    for k, v in o["vs"].items():
        sites = [s for s in PAPER_SITES if s in RC[k] and all(s in c for c in cc)]
        fc = [f1(*sum(np.array(c[s]) for s in sites)) for c in cc]; fr = f1(*sum(np.array(RC[k][s]) for s in sites)); d = float(np.mean(fc) - fr)
        chk(f"{cn} vs {k} paper point estimate", abs(d - v["paper"]["diff"]) < 6e-5 and abs(fr - v["paper"]["ref_f1"]) < 6e-5 and len(sites) == v["paper"]["n_sites"], f"{d:.4f} vs {v['paper']['diff']}")
        b = boot_sites(cc, RC[k], sites); lo, hi = np.percentile(b, [2.5, 97.5]); lo99, hi99 = np.percentile(b, [0.4167, 99.5833])
        ok = abs(lo - v["paper"]["ci"]["95"][0]) < 0.006 and abs(hi - v["paper"]["ci"]["95"][1]) < 0.006; chk(f"{cn} vs {k} paper CI95", ok, f"{lo:.4f},{hi:.4f} vs {v['paper']['ci']['95']}")
        vd = lambda l, h: "better" if l > 0 else ("worse" if h < 0 else "n.s.")
        if vd(lo, hi) != vd(*v["paper"]["ci"]["95"]) or vd(lo99, hi99) != vd(*v["paper"]["ci"]["99.17"]): flips.append(f"{cn} vs {k} paper")
        ref = np.array([RP[k][r["pid"]] > 0.9 for r in ho]); fh = [hf1(p, range(len(ho))) for p in pp]; frh = hf1(ref, range(len(ho))); dh = float(np.mean(fh) - frh)
        chk(f"{cn} vs {k} held-out point estimate", abs(dh - v["heldout"]["diff"]) < 6e-5 and abs(frh - v["heldout"]["ref_f1"]) < 6e-5, f"{dh:.4f} vs {v['heldout']['diff']}")
        b = boot_pts(pp, ref); lo, hi = np.percentile(b, [2.5, 97.5]); lo99, hi99 = np.percentile(b, [0.4167, 99.5833])
        ok = abs(lo - v["heldout"]["ci"]["95"][0]) < 0.006 and abs(hi - v["heldout"]["ci"]["95"][1]) < 0.006; chk(f"{cn} vs {k} held-out CI95", ok, f"{lo:.4f},{hi:.4f} vs {v['heldout']['ci']['95']}")
        if vd(lo, hi) != vd(*v["heldout"]["ci"]["95"]) or vd(lo99, hi99) != vd(*v["heldout"]["ci"]["99.17"]): flips.append(f"{cn} vs {k} held-out")
# (f) optional independent run_testset seed0
f = f"{R3}/verify_testset_seed0/per_site.jsonl"
if os.path.exists(f):
    a0 = load(f"{R3}/arms/s0/per_site.jsonl", "thr0.9_oceanTrue"); b0 = load(f, "thr0.9_oceanTrue")
    chk("arm s0 counts == independent run_testset.py seed0 counts (all sites)", set(a0) == set(b0) and all(a0[s] == b0[s] for s in a0), f"{len(a0)} sites")
res = dict(n_checks=len(checks), n_failed=sum(not c["ok"] for c in checks), bootstrap=a.B, rng=777, verdict_flips_vs_20k=flips, failed=[c for c in checks if not c["ok"]], checks=checks)
json.dump(res, open(a.out, "w"), indent=1); print(res["n_checks"], "checks,", res["n_failed"], "failed; flips:", flips)
for c in res["failed"]: print("FAILED", c)
