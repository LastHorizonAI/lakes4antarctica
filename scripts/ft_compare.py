"""Released (A) vs fine-tuned seeds: paired bootstrap 95% CIs.
(1) DLR paper test sites (16; pixel F1, thr 0.9, coastline mask; pooled counts; site bootstrap; LarsenC-2-1 separate).
(2) Frozen held-out blocks (point F1 at the centre pixel, thr 0.9; AI labels L/N, unsure dropped; block bootstrap).
(3) Human-labelled held-out points (the owner strict, and lenient), small n: counts + exact agreement CI.
'better' only if the 95% CI of the difference excludes 0 (and is > 0).
Usage: python scripts/ft_compare.py --run runs/X --seeds seed0,seed1,seed2"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l4a import ROOT  # noqa
from run_testset import PAPER_SITES  # noqa
from score_spotcheck_v1 import clopper_pearson  # noqa
B = 2000


def f1c(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")


def site_counts(path, key="thr0.9_oceanTrue"):
    d = {}
    for l in open(path):
        r = json.loads(l)
        if "counts" in r: d[r["site"]] = r["counts"][key]
    return d


def verdict(ci):
    return "better" if ci[0] > 0 else ("worse" if ci[1] < 0 else "no detectable difference")


def paired_sites(cA, cBs, sites, seed=0):
    rng = np.random.default_rng(seed); S = len(sites)
    arr = lambda c: np.array([[c[s]["tp"], c[s]["fp"], c[s]["fn"]] for s in sites], float)
    A = arr(cA); Bs = [arr(c) for c in cBs]
    pt = lambda X, i: f1c(*X[i].sum(0))
    full = np.arange(S); base = pt(A, full); out = {"A_f1": round(base, 4), "seeds": []}
    D = np.zeros((B, len(Bs)))
    for b in range(B):
        i = rng.integers(0, S, S); a = pt(A, i)
        for k, X in enumerate(Bs): D[b, k] = pt(X, i) - a
    for k, X in enumerate(Bs):
        ci = np.nanpercentile(D[:, k], [2.5, 97.5]).round(4).tolist(); f = pt(X, full)
        out["seeds"].append(dict(f1=round(f, 4), diff=round(f - base, 4), diff_ci95=ci, verdict=verdict(ci)))
    ok = np.isfinite(D).all(1); md = D[ok].mean(1); ci = np.percentile(md, [2.5, 97.5]).round(4).tolist()
    out["n_boot_valid"] = int(ok.sum()); fs = [s["f1"] for s in out["seeds"]]
    out["seed_mean"] = dict(f1_mean=round(float(np.mean(fs)), 4), f1_sd=round(float(np.std(fs, ddof=1)), 4) if len(fs) > 1 else None,
                            diff=round(float(np.mean(fs)) - base, 4), diff_ci95=ci, verdict=verdict(ci))
    out["per_site"] = {s: dict(A=round(f1c(*A[j]), 4), seeds=[round(f1c(*X[j]), 4) for X in Bs]) for j, s in enumerate(sites)}
    return out


def paired_points(pids, y, blocks, pA, pBs, thr=0.9, seed=0):
    rng = np.random.default_rng(seed); y = np.array(y, bool)
    PA = np.array([pA[p] for p in pids]) > thr; PB = [np.array([q[p] for p in pids]) > thr for q in pBs]
    ub = sorted(set(blocks)); idx = {b: np.where(np.array(blocks) == b)[0] for b in ub}
    def f1(P, i): t = y[i]; q = P[i]; return f1c(int((t & q).sum()), int((~t & q).sum()), int((t & ~q).sum()))
    def cm(P): return dict(tp=int((y & P).sum()), fp=int((~y & P).sum()), fn=int((y & ~P).sum()), tn=int((~y & ~P).sum()))
    full = np.arange(len(y)); base = f1(PA, full)
    out = {"n_points": len(y), "n_lake": int(y.sum()), "n_blocks": len(ub), "A_f1": round(base, 4), "A_cm": cm(PA), "seeds": []}
    D = np.zeros((B, len(PB)))
    for b in range(B):
        i = np.concatenate([idx[ub[k]] for k in rng.integers(0, len(ub), len(ub))]); a = f1(PA, i)
        for k, P in enumerate(PB): D[b, k] = f1(P, i) - a
    for k, P in enumerate(PB):
        ci = np.nanpercentile(D[:, k], [2.5, 97.5]).round(4).tolist(); f = f1(P, full)
        out["seeds"].append(dict(f1=round(f, 4), cm=cm(P), diff=round(f - base, 4), diff_ci95=ci, verdict=verdict(ci),
                                 n_changed=int((P != PA).sum())))
    # A bootstrap resample with no true and no predicted lakes has undefined F1 (NaN) for every model. Those rows are
    # dropped (CI is conditional on F1 being defined) and the number kept is reported, instead of np.nanmean on an
    # all-NaN row (RuntimeWarning "Mean of empty slice").
    ok = np.isfinite(D).all(1); md = D[ok].mean(1); fs = [s["f1"] for s in out["seeds"]]
    ci = np.percentile(md, [2.5, 97.5]).round(4).tolist() if ok.any() else [float("nan")] * 2
    out["n_boot_valid"] = int(ok.sum())
    out["seed_mean"] = dict(f1_mean=round(float(np.mean(fs)), 4), f1_sd=round(float(np.std(fs, ddof=1)), 4) if len(fs) > 1 else None,
                            diff=round(float(np.mean(fs)) - base, 4), diff_ci95=ci, verdict=verdict(ci))
    return out


def human(rows, pA, pBs, col, thr=0.9):
    r = [x for x in rows if x[col] in ("L", "N") and x["pid"] in pA]
    y = np.array([x[col] == "L" for x in r])
    def s(P):
        q = np.array([P[x["pid"]] > thr for x in r]); k = int((q == y).sum())
        return dict(agree=k, n=len(r), agree_ci95_exact=clopper_pearson(k, len(r)), tp=int((y & q).sum()), fp=int((~y & q).sum()),
                    fn=int((y & ~q).sum()), tn=int((~y & ~q).sum()))
    return dict(n=len(r), n_lake=int(y.sum()), A=s(pA), seeds=[s(P) for P in pBs])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--seeds", required=True)
    a = ap.parse_args(); seeds = a.seeds.split(","); R = a.run
    res = {"run": os.path.relpath(R, ROOT), "seeds": seeds, "bootstrap": B}
    cA = site_counts(os.path.join(R, "testset_A", "per_site.jsonl")); cBs = [site_counts(os.path.join(R, f"testset_{s}", "per_site.jsonl")) for s in seeds]
    sites = [s for s in PAPER_SITES if s in cA and all(s in c for c in cBs)]
    res["paper16"] = dict(n_sites=len(sites), **paired_sites(cA, cBs, sites))
    l = "LarsenC-2-1"
    if l in cA: res["LarsenC-2-1"] = dict(A=round(f1c(cA[l]["tp"], cA[l]["fp"], cA[l]["fn"]), 4),
                                          seeds=[round(f1c(c[l]["tp"], c[l]["fp"], c[l]["fn"]), 4) for c in cBs], A_counts=cA[l], seed_counts=[c[l] for c in cBs])
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))))
    pA = json.load(open(os.path.join(R, "points_A.json")))["prob"]; pBs = [json.load(open(os.path.join(R, f"points_{s}.json")))["prob"] for s in seeds]
    ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and r["pid"] in pA]
    res["heldout_ai"] = paired_points([r["pid"] for r in ho], [r["ai_label"] == "L" for r in ho], [r["block"] for r in ho], pA, pBs)
    for shelf in ("Nivlisen", "Riiser", "Baudouin-W", "Baudouin-E"):
        h2 = [r for r in ho if r["aoi"] == shelf]
        if h2: res.setdefault("heldout_ai_by_shelf", {})[shelf] = paired_points([r["pid"] for r in h2], [r["ai_label"] == "L" for r in h2], [r["block"] for r in h2], pA, pBs)
    hh = [r for r in rows if r["split"] == "heldout"]
    res["heldout_human_strict"] = human(hh, pA, pBs, "human_label_strict"); res["heldout_human_lenient"] = human(hh, pA, pBs, "human_label")
    res["n_heldout_points_missing_crop"] = sum(1 for r in rows if r["split"] == "heldout" and r["pid"] not in pA)
    res["note"] = ("Point F1: model prob at the point from one 480x480 crop centred on it (not the full-scene map). "
                   "AI labels are not human-checked. Paired = same sites/blocks resampled for A and the fine-tuned model.")
    json.dump(res, open(os.path.join(R, "compare.json"), "w"), indent=1)
    p, h = res["paper16"], res["heldout_ai"]
    print("paper16 A", p["A_f1"], [(s["f1"], s["diff"], s["diff_ci95"], s["verdict"]) for s in p["seeds"]], p["seed_mean"])
    print("heldout A", h["A_f1"], h["n_points"], h["n_blocks"], [(s["f1"], s["diff"], s["diff_ci95"], s["verdict"]) for s in h["seeds"]], h["seed_mean"])
    print("LarsenC-2-1", res.get("LarsenC-2-1", {}).get("A"), res.get("LarsenC-2-1", {}).get("seeds"))
    print("human strict", res["heldout_human_strict"]); print("human lenient", res["heldout_human_lenient"])


if __name__ == "__main__":
    main()
