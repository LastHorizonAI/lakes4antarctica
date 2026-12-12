"""Round-4 pilot leaderboard (PRE-DECLARED, written 2026-11-29 before any pilot model was scored). Same gate/win rule as r3_compare.py (20,000 resamples).
Primary arm  : pilot  = fine-tune with the SAME recipe as round 3 on ~2x crops (labels v5 pilot crops added); each seed at p>0.9; F1 = mean over seeds; 95% CI of the mean paired difference.
Extra arms   : pilot_ens (mean prob of the seeds @0.9), pilot_dlrens (0.5*A + 0.5*pilot_ens @0.9)  [Bonferroni 99.17% CI, as in r3: same 6-arm family].
Adapter arm  : pilotad (pilot data + REMA adapter): points only (held-out + trusted v2); NO paper16 evaluation (REMA channels exist only for the AOI tiles) -> cannot pass the gate by construction, exploratory.
Gate         : every primary seed and every extra arm must have paper16 F1 >= DLR released.   Win: CI of (arm - ref) > 0 vs DLR AND every public model on paper AND held-out.
Also answers the pilot question: pilot vs round 3 (paired, same test sets).  Usage: python scripts/r4_compare.py --out runs/2026-11-29_r4/compare_r4.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_compare as RC  # noqa
import compare_all as CA  # noqa
import r4_common as C  # noqa
from ft_compare import site_counts, f1c  # noqa
from run_testset import PAPER_SITES  # noqa
R4 = C.R4; R3 = C.R3
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="0,1,2"); a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",") if os.path.exists(f"{R4}/arms/pilot_{s}/per_site.jsonl") and os.path.exists(f"{R4}/points_pilot_{s}.json")]
refs, _ = CA.model_files(); rows = list(csv.DictReader(open(os.path.join(C.ROOT, "labels/labelset_v4.csv"))))
rprob = {k: json.load(open(v[1]))["prob"] for k, v in refs.items()}; rcnt = {k: site_counts(v[0]) for k, v in refs.items()}
pa = {s: json.load(open(f"{R4}/points_pilot_{s}.json"))["prob"] for s in seeds}; A = rprob["DLR_released"]
pids = [p for p in A if all(p in pa[s] for s in seeds)]
PP = {"A": {p: A[p] for p in pids}, **{f"p{s}": {p: pa[s][p] for p in pids} for s in seeds}}
PP["ens"] = {p: float(np.mean([pa[s][p] for s in seeds])) for p in pids}; PP["dlrens"] = {p: 0.5 * A[p] + 0.5 * PP["ens"][p] for p in pids}
ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in p for p in rprob.values()) and r["pid"] in PP["A"]]
refpred = {k: np.array([rprob[k][r["pid"]] > 0.9 for r in ho]) for k in refs}; yv = np.array([r["ai_label"] == "L" for r in ho]); pred = lambda arm: np.array([PP[arm][r["pid"]] > 0.9 for r in ho])
# per-site counts of the extra arms: ens / dlrens are probability averages -> need per-site predictions; they are produced by r4_eval_ens.py into arms/pilot_ens, arms/pilot_dlrens
cnt = lambda arm: site_counts(f"{R4}/arms/{arm}/per_site.jsonl", "thr0.9_oceanTrue")
cands = {"pilot": [(f"p{s}", f"pilot_{s}") for s in seeds]}
for nm, key in (("pilot_ens", "ens"), ("pilot_dlrens", "dlrens")):
    if os.path.exists(f"{R4}/arms/{nm}/per_site.jsonl"): cands[nm] = [(key, nm)]
res = dict(bootstrap=RC.B, seeds=seeds, n_heldout=len(ho), candidates={}, references={})
for k in refs: res["references"][k] = dict(paper_f1=round(float(RC.f1v(*np.array([[rcnt[k][s]["tp"], rcnt[k][s]["fp"], rcnt[k][s]["fn"]] for s in PAPER_SITES if s in rcnt[k]]).sum(0))), 4))
gate_ref = res["references"]["DLR_released"]["paper_f1"]
r3c = {s: site_counts(f"{R3}/arms/s{s}/per_site.jsonl", "thr0.9_oceanTrue") for s in range(3) if os.path.exists(f"{R3}/arms/s{s}/per_site.jsonl")}
r3p = {s: json.load(open(f"{R3}/points_seed{s}.json"))["prob"] for s in range(3) if os.path.exists(f"{R3}/points_seed{s}.json")}
for cn, mem in cands.items():
    cc = [cnt(m[1]) for m in mem]; pp = [pred(m[0]) for m in mem]; o = dict(members=[m[1] for m in mem], vs={})
    for k in refs: o["vs"][k] = dict(paper=RC.paired_sites(cc, rcnt[k]), heldout=RC.paired_points(ho, pp, refpred[k]))
    o["paper16_f1_each"] = o["vs"]["DLR_released"]["paper"]["cand_f1_each"]
    o["gate_noninferior_vs_DLR_paper16"] = dict(ref=gate_ref, each_accepted=[bool(f >= gate_ref) for f in o["paper16_f1_each"]], all_accepted=bool(all(f >= gate_ref for f in o["paper16_f1_each"])))
    v = "verdict95" if cn == "pilot" else "verdict99"
    o["WIN_vs_all"] = bool(all(x["paper"][v] == "better" and x["heldout"][v] == "better" for x in o["vs"].values())); o["win_rule"] = "95% CI > 0" if cn == "pilot" else "Bonferroni 99.17% CI > 0"
    if cn == "pilot" and len(r3c) == 3 and len(r3p) == 3:   # pilot question: more data (2x crops) vs round 3
        r3_ho = [r for r in ho if all(r["pid"] in r3p[s] for s in range(3))]
        o["vs_round3"] = dict(paper=RC.paired_sites(cc, None) if False else None)
        sites = [s for s in PAPER_SITES if all(s in c for c in cc) and all(s in c for c in r3c.values())]
        arr = lambda c: np.array([[c[s]["tp"], c[s]["fp"], c[s]["fn"]] for s in sites], float); Xp = [arr(c) for c in cc]; Xr = [arr(c) for c in r3c.values()]; S = len(sites)
        I = np.random.default_rng(1).integers(0, S, (RC.B, S)); D = np.mean([RC.f1v(*x[I].sum(1).T) for x in Xp], 0) - np.mean([RC.f1v(*x[I].sum(1).T) for x in Xr], 0)
        D = D[np.isfinite(D)]; o["vs_round3"] = dict(paper=dict(n_sites=S, pilot_f1=round(float(np.mean([RC.f1v(*x.sum(0)) for x in Xp])), 4), r3_f1=round(float(np.mean([RC.f1v(*x.sum(0)) for x in Xr])), 4),
                                                                ci95=np.percentile(D, [2.5, 97.5]).round(4).tolist()))
    res["candidates"][cn] = o
json.dump(res, open(a.out, "w"), indent=1)
for k, v in res["references"].items(): print("REF", k, v)
for cn, o in res["candidates"].items():
    print("CAND", cn, "WIN" if o["WIN_vs_all"] else "no win", "| gate", o["gate_noninferior_vs_DLR_paper16"], "| vs_round3", o.get("vs_round3"))
    for k, x in o["vs"].items():
        p, h = x["paper"], x["heldout"]; vv = "verdict95" if cn == "pilot" else "verdict99"
        print(f"   vs {k:13s} paper{p['n_sites']} {p['cand_f1']} vs {p['ref_f1']} d={p['diff']} CI95={p['ci']['95']} {p[vv]} | held {h['cand_f1']} vs {h['ref_f1']} d={h['diff']} CI95={h['ci']['95']} {h[vv]}")
