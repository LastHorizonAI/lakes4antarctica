"""Leaderboard: our fine-tuned models vs EVERY public model we can score for free, on the same test sets.
Candidates (seed mean over 3 seeds): round 1 (runs/2026-11-28_ft) and round 2 (runs/2026-11-28_r2) if present.
References: DLR released (A) + public baselines in runs/2026-11-28_r2/baselines (rules, Chudley U-Net).
Paired bootstrap (2000) of candidate-minus-reference F1: paper16 sites (pooled pixel counts, site resampling; each pair on
the sites both have - baselines lack Enderby x3, see note), LarsenC-2-1 separately, frozen held-out blocks (centre-pixel
F1 vs AI labels, block resampling), human held-out points (agreement counts, exact CI).
A 'win' needs the 95% CI of the difference > 0 against every reference on paper16 AND held-out blocks.
Usage: python scripts/compare_all.py --out runs/2026-11-28_r2/compare_all.json"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_compare import site_counts, f1c, verdict, B  # noqa
from run_testset import PAPER_SITES  # noqa
from score_spotcheck_v1 import clopper_pearson  # noqa
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R1 = os.path.join(ROOT, "runs/2026-11-28_ft"); R2 = os.path.join(ROOT, "runs/2026-11-28_r2"); BL = os.path.join(R2, "baselines")


def model_files():
    refs = {"DLR_released": (os.path.join(R1, "testset_A/per_site.jsonl"), os.path.join(R1, "points_A.json"))}
    for m in ("moussavi2020", "corr2022", "stokes2019", "ndwiice025", "chudley2026"):
        refs[m] = (os.path.join(BL, m, "per_site.jsonl"), os.path.join(BL, f"points_{m}.json"))
    cands = {}
    for name, R in (("ours_round1", R1), ("ours_round2", R2)):
        s = [(os.path.join(R, f"testset_seed{k}/per_site.jsonl"), os.path.join(R, f"points_seed{k}.json")) for k in range(3)]
        if all(os.path.exists(a) and os.path.exists(b) for a, b in s): cands[name] = s
    return refs, cands


def site_arr(c, sites): return np.array([[c[s]["tp"], c[s]["fp"], c[s]["fn"]] for s in sites], float)


def paired_sites(cand_counts, ref_counts, seed=0):
    sites = [s for s in PAPER_SITES if s in ref_counts and all(s in c for c in cand_counts)]
    A = site_arr(ref_counts, sites); Bs = [site_arr(c, sites) for c in cand_counts]; S = len(sites); rng = np.random.default_rng(seed)
    pt = lambda X, i: f1c(*X[i].sum(0)); full = np.arange(S)
    D = np.array([[pt(X, i) - pt(A, i) for X in Bs] for i in (rng.integers(0, S, S) for _ in range(B))])
    ok = np.isfinite(D).all(1); md = D[ok].mean(1); ci = np.percentile(md, [2.5, 97.5]).round(4).tolist()
    fs = [pt(X, full) for X in Bs]
    return dict(n_sites=S, sites_missing=[s for s in PAPER_SITES if s not in sites], ref_f1=round(pt(A, full), 4),
                cand_f1_mean=round(float(np.mean(fs)), 4), cand_f1_seeds=[round(f, 4) for f in fs],
                diff=round(float(np.mean(fs) - pt(A, full)), 4), diff_ci95=ci, verdict=verdict(ci))


def paired_points(ho, cand_probs, ref_prob, seed=0):
    y = np.array([r["ai_label"] == "L" for r in ho]); blocks = [r["block"] for r in ho]; ub = sorted(set(blocks))
    idx = {b: np.where(np.array(blocks) == b)[0] for b in ub}; rng = np.random.default_rng(seed)
    PA = np.array([ref_prob[r["pid"]] for r in ho]) > 0.9; PB = [np.array([q[r["pid"]] for r in ho]) > 0.9 for q in cand_probs]
    f1 = lambda P, i: f1c(int((y[i] & P[i]).sum()), int((~y[i] & P[i]).sum()), int((y[i] & ~P[i]).sum()))
    full = np.arange(len(y))
    D = []
    for _ in range(B):
        i = np.concatenate([idx[ub[k]] for k in rng.integers(0, len(ub), len(ub))]); D.append([f1(P, i) - f1(PA, i) for P in PB])
    D = np.array(D); ok = np.isfinite(D).all(1); ci = np.percentile(D[ok].mean(1), [2.5, 97.5]).round(4).tolist()
    fs = [f1(P, full) for P in PB]
    return dict(n_points=len(y), n_lake=int(y.sum()), n_blocks=len(ub), ref_f1=round(f1(PA, full), 4), cand_f1_mean=round(float(np.mean(fs)), 4),
                cand_f1_seeds=[round(f, 4) for f in fs], diff=round(float(np.mean(fs) - f1(PA, full)), 4), diff_ci95=ci, verdict=verdict(ci))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    refs, cands = model_files(); rows = list(csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v2.csv"))))
    probs = {k: json.load(open(v[1]))["prob"] for k, v in refs.items() if os.path.exists(v[1])}
    counts = {k: site_counts(v[0]) for k, v in refs.items() if os.path.exists(v[0])}
    ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in p for p in probs.values())]
    res = dict(references={}, candidates={}, note=("Baselines are scored with their own published decision rule (no tuning). Rules were "
               "defined on L1C TOA; applied to L2A BOA. Enderby x3 has no bands for baselines (local Sen2Cor SAFE no longer on disk), "
               "so pairs with baselines use 13 paper sites. Held-out point labels are AI labels (not human-checked)."))
    l = "LarsenC-2-1"
    for k, c in counts.items():
        ps = [s for s in PAPER_SITES if s in c]; X = site_arr(c, ps)
        res["references"][k] = dict(paper_sites=len(ps), paper_f1_pooled=round(f1c(*X.sum(0)), 4),
                                    larsenC21=round(f1c(c[l]["tp"], c[l]["fp"], c[l]["fn"]), 4) if l in c else None,
                                    per_site={s: round(f1c(c[s]["tp"], c[s]["fp"], c[s]["fn"]), 4) for s in ps})
        if k in probs:
            P = np.array([probs[k][r["pid"]] for r in ho]) > 0.9; y = np.array([r["ai_label"] == "L" for r in ho])
            res["references"][k]["heldout_f1"] = round(f1c(int((y & P).sum()), int((~y & P).sum()), int((y & ~P).sum())), 4)
            for col, nm in (("human_label_strict", "human_strict"), ("human_label", "human_lenient")):
                hh = [r for r in rows if r["split"] == "heldout" and r[col] in ("L", "N") and r["pid"] in probs[k]]
                ag = sum((probs[k][r["pid"]] > 0.9) == (r[col] == "L") for r in hh)
                res["references"][k][nm] = dict(agree=int(ag), n=len(hh), ci95=clopper_pearson(int(ag), len(hh)))
    for cn, files in cands.items():
        cc = [site_counts(f[0]) for f in files]; cp = [json.load(open(f[1]))["prob"] for f in files]
        out = dict(paper16_vs={}, heldout_vs={}, larsenC21=[round(f1c(c[l]["tp"], c[l]["fp"], c[l]["fn"]), 4) for c in cc])
        for k in counts: out["paper16_vs"][k] = paired_sites(cc, counts[k])
        for k in probs: out["heldout_vs"][k] = paired_points(ho, cp, probs[k])
        for col, nm in (("human_label_strict", "human_strict"), ("human_label", "human_lenient")):
            hh = [r for r in rows if r["split"] == "heldout" and r[col] in ("L", "N") and r["pid"] in cp[0]]
            out[nm] = [dict(agree=int(sum((p[r["pid"]] > 0.9) == (r[col] == "L") for r in hh)), n=len(hh)) for p in cp]
        g = out["paper16_vs"]["DLR_released"]
        out["gate_noninferior_paper16"] = dict(rule="pre-declared: reject a seed whose paper16 F1 (16 sites) is below DLR released",
                                               ref_f1=g["ref_f1"], seeds=[dict(f1=f, accepted=bool(f >= g["ref_f1"])) for f in g["cand_f1_seeds"]])
        out["WIN_vs_all_public"] = bool(all(v["verdict"] == "better" for v in out["paper16_vs"].values()) and all(v["verdict"] == "better" for v in out["heldout_vs"].values()))
        res["candidates"][cn] = out
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["references"].items(): print("REF", k, v.get("paper_sites"), v["paper_f1_pooled"], v.get("heldout_f1"), v.get("larsenC21"), v.get("human_strict"))
    for cn, o in res["candidates"].items():
        print("CAND", cn, "WIN" if o["WIN_vs_all_public"] else "no win")
        for k, v in o["paper16_vs"].items(): print("  paper16 vs", k, v["n_sites"], v["cand_f1_mean"], v["ref_f1"], v["diff"], v["diff_ci95"], v["verdict"])
        for k, v in o["heldout_vs"].items(): print("  heldout vs", k, v["cand_f1_mean"], v["ref_f1"], v["diff"], v["diff_ci95"], v["verdict"])


if __name__ == "__main__":
    main()
