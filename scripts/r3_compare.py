"""Round-3 leaderboard: PRE-DECLARED arms vs DLR released and EVERY public model, paired bootstrap, 20,000 resamples.
Primary arm  : r3 (3 seeds, each at p>0.9; F1 = mean of the 3 seeds; CI of the mean paired difference).
Extra arms   : r3_ens3 (mean prob of 3 seeds @0.9), r3_dlrens (0.5*A + 0.5*ens3 @0.9), A_cal / r3_ens3_cal / r3_dlrens_cal
               (threshold from {0.5,0.7,0.8,0.9,0.95,0.99} maximising point-F1 on TRAIN+VAL points with v4 labels [S counted as not-lake];
               ties -> closest to 0.9; never tuned on test sites / held-out blocks).  6 arms => Bonferroni 99.17% CI for the extras.
References   : DLR_released @0.9, Moussavi 2020, Corr 2022, Stokes 2019, NDWI_ice>0.25, Chudley 2026 (all at their published rule; run in r2).
Tests        : paper16 (pooled pixel F1 over DLR's test sites, site bootstrap; pairs with baselines use the 13 sites they have),
               held-out blocks (centre-pixel F1 vs AI labels, block bootstrap).
Gate         : non-inferiority - every primary seed (and every extra arm) must have paper16 F1 >= DLR released (0.8811).
Win          : 95% CI (primary) / 99.17% CI (extras) of (arm - ref) > 0 vs DLR AND every public model on paper AND held-out.
Usage: python scripts/r3_compare.py --out runs/2026-11-28_r3/compare_r3.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_all as CA  # noqa
from ft_compare import site_counts, f1c  # noqa
from run_testset import PAPER_SITES  # noqa
from score_spotcheck_v1 import clopper_pearson  # noqa
ROOT = CA.ROOT; R3 = os.environ.get("R3_DIR", os.path.join(ROOT, "runs/2026-11-28_r3")); THR = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
B = 20000; LV = {"95": [2.5, 97.5], "99.17": [0.4167, 99.5833]}


def f1v(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), np.nan)


def ci(D):
    ok = np.isfinite(D).all(1); m = D[ok].mean(1)
    return {k: np.percentile(m, v).round(4).tolist() for k, v in LV.items()}, int(ok.sum())


def verdict(c): return "better" if c[0] > 0 else ("worse" if c[1] < 0 else "no detectable difference")


def paired_sites(cands, ref, seed=0):
    """cands: list of per-site count dicts; ref: per-site count dict"""
    sites = [s for s in PAPER_SITES if s in ref and all(s in c for c in cands)]
    arr = lambda c: np.array([[c[s]["tp"], c[s]["fp"], c[s]["fn"]] for s in sites], float)
    A = arr(ref); X = [arr(c) for c in cands]; S = len(sites); I = np.random.default_rng(seed).integers(0, S, (B, S))
    fa = f1v(*A[I].sum(1).T); D = np.stack([f1v(*x[I].sum(1).T) - fa for x in X], 1)
    cis, nv = ci(D); fs = [float(f1v(*x.sum(0))) for x in X]; fr = float(f1v(*A.sum(0)))
    return dict(n_sites=S, missing=[s for s in PAPER_SITES if s not in sites], ref_f1=round(fr, 4), cand_f1=round(float(np.mean(fs)), 4), cand_f1_each=[round(f, 4) for f in fs],
                diff=round(float(np.mean(fs)) - fr, 4), ci=cis, n_boot_valid=nv, verdict95=verdict(cis["95"]), verdict99=verdict(cis["99.17"]))


def paired_points(ho, cands, ref, seed=0):
    """cands: list of bool prediction arrays over ho; ref: bool array"""
    y = np.array([r["ai_label"] == "L" for r in ho]); ub = sorted({r["block"] for r in ho}); bi = np.array([ub.index(r["block"]) for r in ho]); nb = len(ub)
    cnt = lambda P: np.array([[(y & P)[bi == b].sum(), (~y & P)[bi == b].sum(), (y & ~P)[bi == b].sum()] for b in range(nb)], float)
    A = cnt(ref); X = [cnt(p) for p in cands]; I = np.random.default_rng(seed).integers(0, nb, (B, nb))
    fa = f1v(*A[I].sum(1).T); D = np.stack([f1v(*x[I].sum(1).T) - fa for x in X], 1); cis, nv = ci(D)
    fs = [float(f1v(*x.sum(0))) for x in X]; fr = float(f1v(*A.sum(0)))
    return dict(n_points=len(y), n_lake=int(y.sum()), n_blocks=nb, ref_f1=round(fr, 4), cand_f1=round(float(np.mean(fs)), 4), cand_f1_each=[round(f, 4) for f in fs],
                diff=round(float(np.mean(fs)) - fr, 4), ci=cis, n_boot_valid=nv, verdict95=verdict(cis["95"]), verdict99=verdict(cis["99.17"]))


def calibrate(rows, P):
    tv = [r for r in rows if r["split"] in ("train", "val") and r["v4_label"] in ("L", "N", "S") and r["pid"] in P]
    y = np.array([r["v4_label"] == "L" for r in tv]); p = np.array([P[r["pid"]] for r in tv]); tab = {}
    for t in THR:
        q = p > t; tab[t] = round(float(f1v(int((y & q).sum()), int((~y & q).sum()), int((y & ~q).sum()))), 4)
    best = max(THR, key=lambda t: (tab[t], -abs(t - 0.9))); return best, tab, len(tv), int(y.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    refs, _ = CA.model_files(); rows = list(csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))))
    rprob = {k: json.load(open(v[1]))["prob"] for k, v in refs.items()}; rcnt = {k: site_counts(v[0]) for k, v in refs.items()}
    pa = {k: json.load(open(os.path.join(R3, f"points_seed{k}.json")))["prob"] for k in range(3)}; A = rprob["DLR_released"]
    pids = [p for p in A if all(p in pa[k] for k in range(3))]
    PP = {"A": {p: A[p] for p in pids}, **{f"s{k}": {p: pa[k][p] for p in pids} for k in range(3)}}
    PP["ens3"] = {p: float(np.mean([pa[k][p] for k in range(3)])) for p in pids}; PP["dlrens"] = {p: 0.5 * A[p] + 0.5 * PP["ens3"][p] for p in pids}
    arm_counts = lambda arm, t: site_counts(os.path.join(R3, "arms", arm, "per_site.jsonl"), f"thr{t:g}_oceanTrue")
    ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in p for p in rprob.values()) and r["pid"] in PP["A"]]
    cal = {}
    for arm in ("A", "ens3", "dlrens"):
        t, tab, n, nl = calibrate(rows, PP[arm]); cal[arm] = dict(thr=t, f1_by_thr=tab, n_points=n, n_lake=nl)
    cands = {"r3": [(f"s{k}", 0.9) for k in range(3)], "r3_ens3": [("ens3", 0.9)], "r3_dlrens": [("dlrens", 0.9)],
             "A_cal": [("A", cal["A"]["thr"])], "r3_ens3_cal": [("ens3", cal["ens3"]["thr"])], "r3_dlrens_cal": [("dlrens", cal["dlrens"]["thr"])]}
    primary = "r3"; res = dict(bootstrap=B, calibration=cal, n_heldout=len(ho), candidates={}, references={}, dlr_vs_public={})
    pred = lambda arm, t: np.array([PP[arm][r["pid"]] > t for r in ho]); refpred = {k: np.array([rprob[k][r["pid"]] > 0.9 for r in ho]) for k in refs}
    yv = np.array([r["ai_label"] == "L" for r in ho])
    for k in refs:
        P = refpred[k]; res["references"][k] = dict(paper_sites=len([s for s in PAPER_SITES if s in rcnt[k]]),
            paper_f1=round(float(f1v(*np.array([[rcnt[k][s]["tp"], rcnt[k][s]["fp"], rcnt[k][s]["fn"]] for s in PAPER_SITES if s in rcnt[k]]).sum(0))), 4),
            heldout_f1=round(float(f1v(int((yv & P).sum()), int((~yv & P).sum()), int((yv & ~P).sum()))), 4))
    gate_ref = res["references"]["DLR_released"]["paper_f1"]
    for cn, mem in cands.items():
        cc = [arm_counts(m, t) for m, t in mem]; pp = [pred(m, t) for m, t in mem]; o = dict(members=mem, vs={})
        for k in refs: o["vs"][k] = dict(paper=paired_sites(cc, rcnt[k]), heldout=paired_points(ho, pp, refpred[k]))
        o["paper16_f1_each"] = o["vs"]["DLR_released"]["paper"]["cand_f1_each"]
        o["gate_noninferior_vs_DLR_paper16"] = dict(ref=gate_ref, each_accepted=[bool(f >= gate_ref) for f in o["paper16_f1_each"]], all_accepted=bool(all(f >= gate_ref for f in o["paper16_f1_each"])))
        o["larsenC21"] = [round(float(f1c(c["LarsenC-2-1"]["tp"], c["LarsenC-2-1"]["fp"], c["LarsenC-2-1"]["fn"])), 4) for c in cc]
        v = "verdict95" if cn == primary else "verdict99"
        o["WIN_vs_all"] = bool(all(x["paper"][v] == "better" and x["heldout"][v] == "better" for x in o["vs"].values()))
        o["win_rule"] = "95% CI > 0" if cn == primary else "Bonferroni 99.17% CI > 0 (6 pre-declared arms)"
        for col, nm in (("human_label_strict", "human_strict"), ("human_label", "human_lenient")):
            hh = [r for r in rows if r["split"] == "heldout" and r[col] in ("L", "N") and r["pid"] in PP["A"]]
            o[nm] = [dict(agree=int(sum((PP[m][r["pid"]] > t) == (r[col] == "L") for r in hh)), n=len(hh)) for m, t in mem]
        res["candidates"][cn] = o
    for k in refs:
        if k != "DLR_released": res["dlr_vs_public"][k] = dict(paper=paired_sites([rcnt["DLR_released"]], rcnt[k]), heldout=paired_points(ho, [refpred["DLR_released"]], refpred[k]))
    json.dump(res, open(a.out, "w"), indent=1)
    print("calibration", json.dumps(cal))
    for k, v in res["references"].items(): print("REF", k, v)
    for cn, o in res["candidates"].items():
        print("CAND", cn, "WIN" if o["WIN_vs_all"] else "no win", "| gate", o["gate_noninferior_vs_DLR_paper16"], "| LC21", o["larsenC21"])
        for k, x in o["vs"].items():
            p, h = x["paper"], x["heldout"]; vv = "verdict95" if cn == primary else "verdict99"
            print(f"   vs {k:13s} paper{p['n_sites']} {p['cand_f1']} vs {p['ref_f1']} d={p['diff']} CI95={p['ci']['95']} CI99={p['ci']['99.17']} {p[vv]} | held {h['cand_f1']} vs {h['ref_f1']} d={h['diff']} CI95={h['ci']['95']} CI99={h['ci']['99.17']} {h[vv]}")


if __name__ == "__main__": main()
