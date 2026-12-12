"""Score every arm on trusted test set v2 (rules fixed in labels/trusted_v2/RULES.md BEFORE scoring). Centre-pixel p>0.9 (rule baselines: own decision); paired block bootstrap (20,000),
95% CI of (candidate - reference) F1; variants: label_full (with PolarLakes vote) and label_noPL (headline for model-vs-DLR); slices: all, shelf, season<=2020/21 vs later.
Candidates = groups of seeds (mean F1, CI of the mean paired difference), ensembles, pilot arms.  Usage: python scripts/trusted_v2_score.py --out runs/2026-11-29_r4/trusted_v2_scores.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_compare as RC  # noqa
import r4_common as C  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
pts = list(csv.DictReader(open(f"{C.ROOT}/labels/trusted_v2/points.csv")))
P = {"A": C.arm_probs("A")}
for b in C.BASELINES: P[b] = C.arm_probs(b)
for g in ("r1", "r2", "r3", "pilot", "pilotad"):
    for k in range(3):
        n = f"{g}_s{k}" if g in ("r1", "r2", "r3") else f"{g}_{k}"
        p = C.arm_probs(n if g in ("r1", "r2", "r3") else n)
        if p is not None: P[n] = p
for g in ("r1", "r2", "r3", "pilot"):
    mem = [n for n in P if n.startswith(g + "_") and n[len(g) + 1:].lstrip("s").isdigit()]
    if len(mem) >= 2: P[f"{g}_ens"] = {k: float(np.mean([P[m][k] for m in mem])) for k in set.intersection(*[set(P[m]) for m in mem])}
if "r3_ens" in P: P["r3_dlrens"] = {k: 0.5 * P["A"][k] + 0.5 * P["r3_ens"][k] for k in P["r3_ens"] if k in P["A"]}
if "pilot_ens" in P: P["pilot_dlrens"] = {k: 0.5 * P["A"][k] + 0.5 * P["pilot_ens"][k] for k in P["pilot_ens"] if k in P["A"]}
P = {k: v for k, v in P.items() if v is not None}
refs = ["A"] + [b for b in C.BASELINES if b in P]
groups = {}
for g in ("r1", "r2", "r3", "pilot", "pilotad"):
    mem = sorted(n for n in P if n.startswith(g + "_") and n != f"{g}_ens" and n != f"{g}_dlrens")
    if g == "pilot": mem = [m for m in mem if m not in ("pilot_ens", "pilot_dlrens")]
    if mem: groups[g] = mem
for n in ("r1_ens", "r2_ens", "r3_ens", "r3_dlrens", "pilot_ens", "pilot_dlrens"):
    if n in P: groups[n] = [n]
res = dict(n_points_csv=len(pts), arms=sorted(P), groups=groups, variants={})
for var in ("label_full", "label_noPL"):
    T = [r for r in pts if r[var] in ("L", "N") and all(r["pid"] in P[k] for k in P)]
    if not T: continue
    def rows(sub): return [dict(ai_label=r[var], block=r["block"], pid=r["pid"]) for r in sub]
    def counts(sub, k):
        y = np.array([r[var] == "L" for r in sub]); q = np.array([P[k][r["pid"]] > (0.5 if k in C.BASELINES else 0.9) for r in sub])
        tp, fp, fn, tn = int((y & q).sum()), int((~y & q).sum()), int((y & ~q).sum()), int((~y & ~q).sum()); return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=round(float(RC.f1v(tp, fp, fn)), 4))
    slices = {"all": T, "late_2021+": [r for r in T if int(r["season"][:4]) >= 2021], "early_<=2020": [r for r in T if int(r["season"][:4]) <= 2020]}
    for aoi in sorted({r["aoi"] for r in T}): slices[aoi] = [r for r in T if r["aoi"] == aoi]
    out = {}
    for sl, sub in slices.items():
        nb = len({r["block"] for r in sub}); lake = sum(r[var] == "L" for r in sub)
        if nb < 3 or lake < 2: out[sl] = dict(n=len(sub), n_lake=lake, n_blocks=nb, skipped="too few lakes/blocks"); continue
        ho = rows(sub); d = dict(n=len(sub), n_lake=lake, n_blocks=nb, counts={k: counts(sub, k) for k in P}, vs={})
        pr = lambda k: np.array([P[k][r["pid"]] > (0.5 if k in C.BASELINES else 0.9) for r in sub])
        for gname, mem in groups.items():
            d["vs"][gname] = {rf: RC.paired_points(ho, [pr(m) for m in mem], pr(rf)) for rf in refs if rf not in mem}
        out[sl] = d
    res["variants"][var] = out
json.dump(res, open(a.out, "w"), indent=1)
for var, out in res["variants"].items():
    for sl, d in out.items():
        if "skipped" in d: print(var, sl, d); continue
        print("==", var, sl, "n", d["n"], "lake", d["n_lake"], "blocks", d["n_blocks"])
        print("   F1:", {k: c["f1"] for k, c in d["counts"].items()})
        for g, v in d["vs"].items():
            x = v.get("A"); 
            if x: print(f"   {g:12s} vs A: diff {x['diff']} CI95 {x['ci']['95']} {x['verdict95']}")
