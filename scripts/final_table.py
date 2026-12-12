"""Final leaderboard table for round 2 (+ seed ensembles, + DLR vs every public baseline), paired bootstrap 95% CIs.
Uses compare_all's functions. Bootstrap 20000 resamples here (2000 in compare_all gave one borderline-CI flip).
Output runs/2026-11-28_r2/final_table.json and notes/metrics-2026-11-28-round2.md rows are written from it by hand-check.
Usage: python scripts/final_table.py"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_all as CA  # noqa
from ft_compare import site_counts, f1c  # noqa
CA.B = 20000
R1, R2, BL = CA.R1, CA.R2, CA.BL
rows = list(csv.DictReader(open(os.path.join(CA.ROOT, "labels/labelset_v2.csv"))))
refs, cands = CA.model_files()
probs = {k: json.load(open(v[1]))["prob"] for k, v in refs.items()}; counts = {k: site_counts(v[0]) for k, v in refs.items()}
for g in ("r1", "r2", "all6"):   # ensembles as extra candidates (one model each)
    f = os.path.join(R2, f"ens_{g}/per_site.jsonl"); p = os.path.join(R2, f"points_ens_{g}.json")
    if os.path.exists(f) and os.path.exists(p): cands["ens_" + g] = [(f, p)]
for k in range(3):
    for n, R in (("r1", R1), ("r2", R2)): cands[f"{n}_seed{k}"] = [(os.path.join(R, f"testset_seed{k}/per_site.jsonl"), os.path.join(R, f"points_seed{k}.json"))]
ho = [r for r in rows if r["split"] == "heldout" and r["ai_label"] in ("L", "N") and all(r["pid"] in p for p in probs.values())]
out = {"n_heldout_points": len(ho), "bootstrap": CA.B, "candidates": {}, "dlr_vs_public": {}}
def pack(cc, cp, refname, rc, rp):
    a = CA.paired_sites(cc, rc); b = CA.paired_points(ho, cp, rp)
    return dict(paper=dict(n_sites=a["n_sites"], cand=a["cand_f1_mean"], ref=a["ref_f1"], diff=a["diff"], ci=a["diff_ci95"], verdict=a["verdict"]),
                heldout=dict(cand=b["cand_f1_mean"], ref=b["ref_f1"], diff=b["diff"], ci=b["diff_ci95"], verdict=b["verdict"]))
for cn, files in cands.items():
    cc = [site_counts(f[0]) for f in files]; cp = [json.load(open(f[1]))["prob"] for f in files]
    for p in cp: assert all(r["pid"] in p for r in ho)
    out["candidates"][cn] = {k: pack(cc, cp, k, counts[k], probs[k]) for k in refs}
    out["candidates"][cn]["WIN_vs_all"] = bool(all(v["paper"]["verdict"] == "better" and v["heldout"]["verdict"] == "better" for k, v in out["candidates"][cn].items() if k != "WIN_vs_all"))
for k in refs:
    if k == "DLR_released": continue
    out["dlr_vs_public"][k] = pack([counts["DLR_released"]], [probs["DLR_released"]], k, counts[k], probs[k])
json.dump(out, open(os.path.join(R2, "final_table.json"), "w"), indent=1)
for cn, o in out["candidates"].items():
    print(cn, "WIN" if o["WIN_vs_all"] else "no win")
    for k in refs:
        v = o[k]; print("   vs", k, "paper", v["paper"]["n_sites"], v["paper"]["cand"], v["paper"]["ref"], v["paper"]["ci"], v["paper"]["verdict"], "| heldout", v["heldout"]["cand"], v["heldout"]["ref"], v["heldout"]["ci"], v["heldout"]["verdict"])
print("DLR vs public")
for k, v in out["dlr_vs_public"].items(): print("  ", k, v["paper"], v["heldout"])
