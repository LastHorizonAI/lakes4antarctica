"""Score every model on trusted test set v1 (labels/trusted_v1/points.csv; rules fixed in RULES.md before scoring).
Centre-pixel p>0.9 (baselines: own rule), F1 + tp/fp/fn/tn; paired block bootstrap (20,000) of candidate - reference, 95% CI
(Bonferroni 99.17% CI also shown for the r3 extra arms).  Slices: all, PL-free seasons (2024/25+2025/26), by shelf (counts only).
Usage: python scripts/trusted_score.py --out runs/2026-11-28_r3/trusted_scores.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_compare as RC  # noqa
ROOT = RC.ROOT; R1 = f"{ROOT}/runs/2026-11-28_ft"; R2 = f"{ROOT}/runs/2026-11-28_r2"; R3 = f"{ROOT}/runs/2026-11-28_r3"
pj = lambda p: json.load(open(p))["prob"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
T = [r for r in csv.DictReader(open(f"{ROOT}/labels/trusted_v1/points.csv")) if r["trusted"] in ("L", "N")]
P = {"DLR_released": pj(f"{R1}/points_A.json")}
for m in ("moussavi2020", "corr2022", "stokes2019", "ndwiice025", "chudley2026"): P[m] = pj(f"{R2}/baselines/points_{m}.json")
refs = list(P)
for n, R in (("r1", R1), ("r2", R2), ("r3", R3)):
    for k in range(3):
        f = f"{R}/points_seed{k}.json"
        if os.path.exists(f): P[f"{n}_s{k}"] = pj(f)
for n in ("r1", "r2"):
    if os.path.exists(f"{R2}/points_ens_{n}.json"): P[f"ens_{n}"] = pj(f"{R2}/points_ens_{n}.json")
if "r3_s2" in P:
    P["r3_ens3"] = {p: float(np.mean([P[f"r3_s{k}"][p] for k in range(3)])) for p in P["r3_s0"]}; P["r3_dlrens"] = {p: 0.5 * P["DLR_released"][p] + 0.5 * P["r3_ens3"][p] for p in P["r3_ens3"]}
cal = json.load(open(f"{R3}/compare_r3.json"))["calibration"] if os.path.exists(f"{R3}/compare_r3.json") else {}
cands = {"r1": ["r1_s0", "r1_s1", "r1_s2"], "r2": ["r2_s0", "r2_s1", "r2_s2"], "ens_r1": ["ens_r1"], "ens_r2": ["ens_r2"]}
if "r3_ens3" in P:
    cands.update({"r3": ["r3_s0", "r3_s1", "r3_s2"], "r3_ens3": ["r3_ens3"], "r3_dlrens": ["r3_dlrens"]})
thr = {k: 0.9 for k in P}
for k, arm in (("A_cal", "A"), ("r3_ens3_cal", "ens3"), ("r3_dlrens_cal", "dlrens")):
    if arm in cal: P[k] = P[{"A": "DLR_released", "ens3": "r3_ens3", "dlrens": "r3_dlrens"}[arm]]; thr[k] = cal[arm]["thr"]; cands[k] = [k]
ok = [r for r in T if all(r["pid"] in p for p in P.values())]
def rows(sub): return [dict(ai_label=r["trusted"], block=r["block"], pid=r["pid"]) for r in sub]
def counts(sub, key):
    y = np.array([r["trusted"] == "L" for r in sub]); q = np.array([P[key][r["pid"]] > thr[key] for r in sub])
    return dict(tp=int((y & q).sum()), fp=int((~y & q).sum()), fn=int((y & ~q).sum()), tn=int((~y & ~q).sum()), f1=round(float(RC.f1v(int((y & q).sum()), int((~y & q).sum()), int((y & ~q).sum()))), 4))
out = dict(n_trusted=len(ok), slices={})
for sl, sub in (("all", ok), ("PL_free_2024-26", [r for r in ok if r["season"] != "2023-24"]), ("PL_2023-24", [r for r in ok if r["season"] == "2023-24"])):
    if len({r["block"] for r in sub}) < 3: continue
    ho = rows(sub); lab = sum(r["trusted"] == "L" for r in sub); d = dict(n=len(sub), n_lake=lab, n_blocks=len({r["block"] for r in sub}), counts={k: counts(sub, k) for k in P}, vs={})
    for cn, mem in cands.items():
        d["vs"][cn] = {}
        for rf in refs + (["A_cal"] if "A_cal" in P else []):
            if cn == rf: continue
            rp = np.array([P[rf][r["pid"]] > thr[rf] for r in sub]); cp = [np.array([P[m][r["pid"]] > thr[m] for r in sub]) for m in mem]
            d["vs"][cn][rf] = RC.paired_points(ho, cp, rp)
    d["dlr_vs_public"] = {rf: RC.paired_points(ho, [np.array([P["DLR_released"][r["pid"]] > 0.9 for r in sub])], np.array([P[rf][r["pid"]] > 0.9 for r in sub])) for rf in refs[1:]}
    out["slices"][sl] = d
json.dump(out, open(a.out, "w"), indent=1)
for sl, d in out["slices"].items():
    print("==", sl, "n", d["n"], "lake", d["n_lake"], "blocks", d["n_blocks"])
    for k, c in d["counts"].items(): print(f"  {k:14s}", c)
    for cn, v in d["vs"].items():
        print(" ", cn, "vs DLR:", {r: (x["diff"], x["ci"]["95"], x["verdict95"]) for r, x in v.items() if r == "DLR_released"})
