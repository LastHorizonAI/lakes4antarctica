"""Aggregate per_site.jsonl of a test-set run into metrics.json (pooled pixel metrics as in the paper)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import metrics  # noqa: E402

PAPER = {  # Koehler et al. 2026, Environmental Data Science, doi:10.1017/eds.2026.10065, Table 3 (all 16 sites pooled)
    "thr0.9": dict(recall=0.915, precision=0.912, f1=0.913),
    "thr0.99": dict(recall=0.794, precision=0.982, f1=0.878),
    "per_site_quoted_in_text": {"GeorgeVI-7-1": {"thr0.9": 0.88, "thr0.99": 0.95},
                                "LarsenC-1-2": {"thr0.9": 0.45, "thr0.99": 0.70},
                                "Hull-1-2": "all classifiers between 0.4 and 0.66"},
    "note": "Per-site values: Supplementary Table S3 (data/paper/table_s3.json). The text's GeorgeVI-7-1 "
            "99% value (0.95) disagrees with Table S3 (0.846).",
}
S3 = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "paper", "table_s3.json")))


def paper_pooled(rs, thr):
    """Paper-equivalent pooled metrics on a subset of sites, derived from Table S3 per-site recall/precision
    and the number of labelled lake pixels (tp + fn) in the released labels. Assumes DLR scored on the same
    label rasters; derived, not published."""
    tp = fp = fn = 0.0
    for r in rs:
        m = S3[r["site"]][thr]
        n = r["counts"][f"{thr}_oceanFalse"]["tp"] + r["counts"][f"{thr}_oceanFalse"]["fn"]
        t = m["recall"] * n
        tp += t; fn += n - t; fp += t / m["precision"] - t
    return dict(precision=round(tp / (tp + fp), 4), recall=round(tp / (tp + fn), 4),
                f1=round(2 * tp / (2 * tp + fp + fn), 4), iou=round(tp / (tp + fp + fn), 4))


def main(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "per_site.jsonl"))]
    last = {}
    for r in rows:              # later lines (re-runs of a site) override earlier ones
        last[r["site"]] = r
    rows = list(last.values())
    ok = [r for r in rows if "counts" in r]
    out = dict(run=os.path.basename(os.path.abspath(run)), paper_reported=PAPER,
               sites_scored=[r["site"] for r in ok], sites_failed={r["site"]: r["error"] for r in rows if "error" in r},
               subsets={})
    subsets = {"paper_16_sites_available": [r for r in ok if r["in_paper_test_set"]],
               "all_spreadsheet_test_sites_available": ok}
    for name, rs in subsets.items():
        sub = dict(n_sites=len(rs), sites=[r["site"] for r in rs], variants={})
        for v in ["thr0.9_oceanFalse", "thr0.9_oceanTrue", "thr0.99_oceanFalse", "thr0.99_oceanTrue"]:
            cs = [r["counts"][v] for r in rs]
            tot = metrics.pooled(cs)
            sc = metrics.scores(tot)
            sub["variants"][v] = dict(pooled_counts=tot, **{k: round(x, 4) for k, x in sc.items()},
                                      site_bootstrap95_f1=[round(x, 4) for x in metrics.site_bootstrap_f1(cs)],
                                      mean_of_site_f1=round(sum(metrics.scores(c)["f1"] for c in cs) / len(cs), 4),
                                      per_site={r["site"]: {k: round(x, 4) for k, x in metrics.scores(r["counts"][v]).items()}
                                                for r in rs})
        sub["paper_equivalent_pooled_on_this_subset"] = {t: paper_pooled([r for r in rs if r["site"] in S3], t)
                                                         for t in ("thr0.9", "thr0.99")}
        sub["paper_per_site_f1"] = {r["site"]: {t: S3[r["site"]][t]["f1"] for t in ("thr0.9", "thr0.99", "RF")}
                                    for r in rs if r["site"] in S3}
        out["subsets"][name] = sub
    out["per_site_inputs"] = {r["site"]: {k: r.get(k) for k in ["date", "scene_id", "item_id", "item_source", "item_baseline",
                                                                "product_uri", "offset", "offset_reason", "window_px",
                                                                "tiles", "ocean_frac_in_window", "in_paper_test_set", "sec"]}
                              for r in ok}
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    for name, sub in out["subsets"].items():
        print(f"== {name}: {sub['n_sites']} sites")
        for v, m in sub["variants"].items():
            print(f"  {v:20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} IoU={m['iou']:.3f} "
                  f"boot95={m['site_bootstrap95_f1']} meanSiteF1={m['mean_of_site_f1']:.3f}")
        print("  paper-equivalent pooled on same sites:", sub["paper_equivalent_pooled_on_this_subset"])
    sub = out["subsets"]["all_spreadsheet_test_sites_available"]
    print("per-site F1 @0.9 (ours no-ocean | paper):")
    for st, m in sub["variants"]["thr0.9_oceanFalse"]["per_site"].items():
        print(f"  {st:14s} ours={m['f1']:.3f}  paper={S3.get(st, {}).get('thr0.9', {}).get('f1', 'n/a')}")
    print("failed:", out["sites_failed"])


if __name__ == "__main__":
    main(sys.argv[1])
