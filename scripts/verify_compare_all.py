"""Independent re-computation of compare_all.json (separate code path, RNG seed 777, 5000 resamples) from raw
per-site counts and per-point decisions. Point estimates must match exactly; CIs must agree within bootstrap noise (0.01)
and give the same verdict. Usage: python scripts/verify_compare_all.py runs/2026-11-28_r2"""
import csv, json, os, sys
import numpy as np
R2 = sys.argv[1]; ROOT = "."; FT = "runs/2026-11-28_ft"
C = json.load(open(os.path.join(R2, "compare_all.json")))
SITES = ["Abbott-1-1","Enderby-1-1","Enderby-1-2","Enderby-1-3","GeorgeVI-7-1","Hull-1-1","Hull-1-2","LarsenC-1-1","LarsenC-1-2",
         "Moscow-1-1","Moscow-1-2","Nivlisen-1-1","Nivlisen-1-2","Roi-1-1","Roi-1-2","Roi-1-3"]
def cnt(p):
    d = {}
    for l in open(p):
        r = json.loads(l)
        if "counts" in r: d[r["site"]] = np.array([r["counts"]["thr0.9_oceanTrue"][k] for k in ("tp", "fp", "fn")], float)
    return d
def F(v): tp, fp, fn = v; return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan
refs = {"DLR_released": (f"{FT}/testset_A/per_site.jsonl", f"{FT}/points_A.json")}
for m in ("moussavi2020","corr2022","stokes2019","ndwiice025","chudley2026"):
    refs[m] = (f"{R2}/baselines/{m}/per_site.jsonl", f"{R2}/baselines/points_{m}.json")
cands = {"ours_round1": [(f"{FT}/testset_seed{k}/per_site.jsonl", f"{FT}/points_seed{k}.json") for k in range(3)],
         "ours_round2": [(f"{R2}/testset_seed{k}/per_site.jsonl", f"{R2}/points_seed{k}.json") for k in range(3)]}
rc = {k: cnt(v[0]) for k, v in refs.items()}; rp = {k: json.load(open(v[1]))["prob"] for k, v in refs.items()}
rows = list(csv.DictReader(open("labels/labelset_v2.csv")))
ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in p for p in rp.values())]
y = np.array([r["ai_label"] == "L" for r in ho]); blk = np.array([r["block"] for r in ho]); ub = sorted(set(blk)); idx = {b: np.where(blk == b)[0] for b in ub}
rep = {"n_heldout": [len(ho), int(y.sum()), len(ub)]}; ok = True
def chk(n, a, b, tol=1e-4):
    global ok
    g = bool(abs(a - b) <= tol); ok &= g; rep[n] = dict(recomputed=round(float(a), 4), compare_all=b, match=g)
def verd(ci): return "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "no detectable difference"
def pf1(P, i): t = y[i]; q = P[i]; return F((int((t&q).sum()), int((~t&q).sum()), int((t&~q).sum())))
rng = np.random.default_rng(777); B = 5000
for k in refs:
    sites = [s for s in SITES if s in rc[k]]; X = np.array([rc[k][s] for s in sites])
    chk(f"ref.{k}.paper_f1", F(X.sum(0)), C["references"][k]["paper_f1_pooled"]); rep[f"ref.{k}.n_sites"] = len(sites)
    P = np.array([rp[k][r["pid"]] for r in ho]) > 0.9; chk(f"ref.{k}.heldout_f1", pf1(P, np.arange(len(y))), C["references"][k]["heldout_f1"])
    if "LarsenC-2-1" in rc[k]: chk(f"ref.{k}.larsenC21", F(rc[k]["LarsenC-2-1"]), C["references"][k]["larsenC21"])
for cn, files in cands.items():
    cc = [cnt(f[0]) for f in files]; cp = [json.load(open(f[1]))["prob"] for f in files]; co = C["candidates"][cn]
    for k in refs:
        sites = [s for s in SITES if s in rc[k] and all(s in c for c in cc)]; S = len(sites)
        A = np.array([rc[k][s] for s in sites]); Bs = [np.array([c[s] for s in sites]) for c in cc]
        full = np.arange(S); f_c = np.mean([F(X.sum(0)) for X in Bs]); f_r = F(A.sum(0)); D = []
        for _ in range(B):
            i = rng.integers(0, S, S); D.append(np.mean([F(X[i].sum(0)) for X in Bs]) - F(A[i].sum(0)))
        D = np.array(D); ci = np.percentile(D[np.isfinite(D)], [2.5, 97.5]); v = co["paper16_vs"][k]
        chk(f"{cn}.paper.vs.{k}.cand_f1", f_c, v["cand_f1_mean"]); chk(f"{cn}.paper.vs.{k}.ref_f1", f_r, v["ref_f1"]); chk(f"{cn}.paper.vs.{k}.diff", f_c - f_r, v["diff"])
        rep[f"{cn}.paper.vs.{k}.ci"] = dict(n_sites=S, recomputed=ci.round(4).tolist(), compare_all=v["diff_ci95"], verdict_recomputed=verd(ci), verdict_compare_all=v["verdict"],
                                            ci_close=bool(np.abs(ci - np.array(v["diff_ci95"])).max() < 0.01), same_verdict=verd(ci) == v["verdict"])
        ok &= rep[f"{cn}.paper.vs.{k}.ci"]["ci_close"] and rep[f"{cn}.paper.vs.{k}.ci"]["same_verdict"]
        PA = np.array([rp[k][r["pid"]] for r in ho]) > 0.9; PB = [np.array([p[r["pid"]] for r in ho]) > 0.9 for p in cp]; D = []
        for _ in range(B):
            i = np.concatenate([idx[ub[j]] for j in rng.integers(0, len(ub), len(ub))]); D.append(np.mean([pf1(P, i) for P in PB]) - pf1(PA, i))
        D = np.array(D); ci = np.percentile(D[np.isfinite(D)], [2.5, 97.5]); v = co["heldout_vs"][k]; fa = np.arange(len(y))
        chk(f"{cn}.heldout.vs.{k}.cand_f1", np.mean([pf1(P, fa) for P in PB]), v["cand_f1_mean"]); chk(f"{cn}.heldout.vs.{k}.ref_f1", pf1(PA, fa), v["ref_f1"])
        rep[f"{cn}.heldout.vs.{k}.ci"] = dict(recomputed=ci.round(4).tolist(), compare_all=v["diff_ci95"], verdict_recomputed=verd(ci), verdict_compare_all=v["verdict"],
                                              ci_close=bool(np.abs(ci - np.array(v["diff_ci95"])).max() < 0.01), same_verdict=verd(ci) == v["verdict"])
        ok &= rep[f"{cn}.heldout.vs.{k}.ci"]["ci_close"] and rep[f"{cn}.heldout.vs.{k}.ci"]["same_verdict"]
    l = "LarsenC-2-1"; chk(f"{cn}.larsenC21_seed_mean", np.mean([F(c[l]) for c in cc]), float(np.mean(co["larsenC21"])), 2e-4)
    for col, nm in (("human_label_strict", "human_strict"), ("human_label", "human_lenient")):
        hh = [r for r in rows if r["split"] == "heldout" and r[col] in ("L", "N") and r["pid"] in cp[0]]
        mine = [int(sum((p[r["pid"]] > 0.9) == (r[col] == "L") for r in hh)) for p in cp]; th = [s["agree"] for s in co[nm]]
        rep[f"{cn}.{nm}"] = dict(n=len(hh), recomputed=mine, compare_all=th, match=mine == th); ok &= mine == th
    seeds_ok = [bool(F(sum(c[s] for s in SITES)) >= C["references"]["DLR_released"]["paper_f1_pooled"]) for c in cc]
    rep[f"{cn}.gate_per_seed_ge_DLR_paper16"] = dict(recomputed=seeds_ok, compare_all=[s["accepted"] for s in co["gate_noninferior_paper16"]["seeds"]],
                                                     match=seeds_ok == [s["accepted"] for s in co["gate_noninferior_paper16"]["seeds"]]); ok &= rep[f"{cn}.gate_per_seed_ge_DLR_paper16"]["match"]
    rep[f"{cn}.WIN_recomputed"] = bool(all(rep[f"{cn}.paper.vs.{k}.ci"]["verdict_recomputed"] == "better" and rep[f"{cn}.heldout.vs.{k}.ci"]["verdict_recomputed"] == "better" for k in refs))
    ok &= rep[f"{cn}.WIN_recomputed"] == co["WIN_vs_all_public"]
rep["ALL_OK"] = bool(ok); json.dump(rep, open(os.path.join(R2, "verify_compare_all.json"), "w"), indent=1)
bad = {k: v for k, v in rep.items() if isinstance(v, dict) and (v.get("match") is False or v.get("ci_close") is False or v.get("same_verdict") is False)}
print("ALL_OK", ok, "n_checks", len(rep), "mismatches", json.dumps(bad, indent=1)[:3000])
