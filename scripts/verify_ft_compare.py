"""Independent re-computation of compare.json from raw per-seed outputs (different code path + RNG seed).
Checks point estimates exactly; CIs within bootstrap noise. Usage: python scripts/verify_ft_compare.py runs/X"""
import csv, json, os, sys
import numpy as np
R = sys.argv[1]; C = json.load(open(os.path.join(R, "compare.json"))); seeds = C["seeds"]
SITES = ["Abbott-1-1","Enderby-1-1","Enderby-1-2","Enderby-1-3","GeorgeVI-7-1","Hull-1-1","Hull-1-2","LarsenC-1-1","LarsenC-1-2",
         "Moscow-1-1","Moscow-1-2","Nivlisen-1-1","Nivlisen-1-2","Roi-1-1","Roi-1-2","Roi-1-3"]
def cnt(run):
    d = {}
    for l in open(os.path.join(R, run, "per_site.jsonl")):
        r = json.loads(l)
        if "counts" in r: d[r["site"]] = r["counts"]["thr0.9_oceanTrue"]
    return d
def f1(tp, fp, fn): return 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else np.nan
A = cnt("testset_A"); Bs = [cnt("testset_" + s) for s in seeds]
M = lambda c: np.array([[c[s]["tp"], c[s]["fp"], c[s]["fn"]] for s in SITES], float)
MA, MB = M(A), [M(b) for b in Bs]
rep = {}; ok = True
def chk(name, mine, theirs, tol=1e-4):
    global ok
    good = abs(mine - theirs) <= tol; ok &= good; rep[name] = dict(recomputed=round(float(mine), 4), compare_json=theirs, match=bool(good))
chk("paper16.A", f1(*MA.sum(0)), C["paper16"]["A_f1"])
fs = [f1(*X.sum(0)) for X in MB]
for k, f in enumerate(fs): chk(f"paper16.{seeds[k]}", f, C["paper16"]["seeds"][k]["f1"])
chk("paper16.seed_mean", np.mean(fs), C["paper16"]["seed_mean"]["f1_mean"])
rng = np.random.default_rng(12345); D = []
for _ in range(5000):
    i = rng.integers(0, 16, 16); a = f1(*MA[i].sum(0)); D.append(np.mean([f1(*X[i].sum(0)) for X in MB]) - a)
rep["paper16.seed_mean_ci_recomputed_5000_rng12345"] = np.percentile(D, [2.5, 97.5]).round(4).tolist()
rep["paper16.seed_mean_ci_compare_json"] = C["paper16"]["seed_mean"]["diff_ci95"]
l = "LarsenC-2-1"; chk("LarsenC-2-1.A", f1(A[l]["tp"], A[l]["fp"], A[l]["fn"]), C[l]["A"])
for k, b in enumerate(Bs): chk(f"LarsenC-2-1.{seeds[k]}", f1(b[l]["tp"], b[l]["fp"], b[l]["fn"]), C[l]["seeds"][k])
rows = list(csv.DictReader(open("labels/labelset_v2.csv")))
pA = json.load(open(os.path.join(R, "points_A.json")))["prob"]; pB = [json.load(open(os.path.join(R, f"points_{s}.json")))["prob"] for s in seeds]
ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and r["pid"] in pA]
y = np.array([r["ai_label"] == "L" for r in ho])
def pf1(P): q = np.array([P[r["pid"]] > 0.9 for r in ho]); return f1((y&q).sum(), (~y&q).sum(), (y&~q).sum())
chk("heldout.A", pf1(pA), C["heldout_ai"]["A_f1"]); hs = [pf1(P) for P in pB]
for k, f in enumerate(hs): chk(f"heldout.{seeds[k]}", f, C["heldout_ai"]["seeds"][k]["f1"])
chk("heldout.seed_mean", np.mean(hs), C["heldout_ai"]["seed_mean"]["f1_mean"])
rep["heldout.n_points/lake/blocks"] = [len(ho), int(y.sum()), len({r["block"] for r in ho})]
for col, key in (("human_label_strict", "heldout_human_strict"), ("human_label", "heldout_human_lenient")):
    hh = [r for r in rows if r["split"] == "heldout" and r[col] in ("L", "N") and r["pid"] in pA]
    yy = np.array([r[col] == "L" for r in hh])
    ag = lambda P: int(((np.array([P[r["pid"]] > 0.9 for r in hh])) == yy).sum())
    mine = [ag(pA)] + [ag(P) for P in pB]; theirs = [C[key]["A"]["agree"]] + [s["agree"] for s in C[key]["seeds"]]
    rep[key] = dict(n=len(hh), agree_recomputed=mine, agree_compare_json=theirs, match=mine == theirs); ok &= mine == theirs
# all human-labelled points (any split) for context only (train-split points were used in training -> not a test)
rep["ALL_OK"] = bool(ok); print(json.dumps(rep, indent=1)); json.dump(rep, open(os.path.join(R, "verify_compare.json"), "w"), indent=1)
