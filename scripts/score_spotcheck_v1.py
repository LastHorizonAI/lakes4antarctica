"""Score the filled-in human spot check (spotcheck/2026-11-28/spotcheck_answers.csv) against the AI labels and the model
(p>0.9) using the hidden key.

human_label accepts lake / not lake / unsure (also L / N / U). Two readings (2026-11-28):
  lenient - every human_label as written (hedged single guesses with '?' count as his label)
  strict  - rows whose note contains "[interp: hedged" become unsure (U)
Unsure rows are excluded from scoring. Small n everywhere: agreement gets an exact (Clopper-Pearson) 95% CI, lake-class
F1 a percentile point-bootstrap 95% CI (2000 resamples, seed 0). The sample is stratified (hard cases over-represented),
so nothing here is area-weighted accuracy.

Usage: python scripts/score_spotcheck_v1.py [answers.csv] [--json out.json]   (prints both readings)
"""
import csv, json, os, sys
from collections import Counter
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "spotcheck", "2026-11-28")
M = {"lake": "L", "l": "L", "not lake": "N", "n": "N", "not_lake": "N", "unsure": "U", "u": "U"}


def norm(s):
    return M[s.strip().lower()]


def is_hedged(note):
    return "[interp: hedged" in (note or "")


def human_labels(rows, mode):
    assert mode in ("lenient", "strict")
    out = {}
    for r in rows:
        if not r["human_label"].strip():
            continue
        h = norm(r["human_label"])
        if mode == "strict" and is_hedged(r.get("note", "")):
            h = "U"
        out[r["id"]] = h
    return out


def clopper_pearson(k, n, a=0.05):
    if n == 0:
        return [None, None]
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [round(lo, 3), round(hi, 3)]


def prf(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum()); tn = int((~y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1)


def boot_f1(y, p, B=2000, seed=0):
    y, p = np.asarray(y, bool), np.asarray(p, bool); n = len(y)
    if n < 2 or not (y | p).any():
        return [None, None]
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rng.integers(0, n, n); f = prf(y[i], p[i])["f1"]
        if f is not None:
            v.append(f)
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if v else [None, None]


def score_group(ids, H, key):
    dec = [i for i in ids if H.get(i, "U") != "U"]
    y = [H[i] == "L" for i in dec]
    p = [key[i]["our_pred"] == "1" for i in dec]
    m = prf(y, p)
    agree = sum(a == b for a, b in zip(y, p))
    r = {"n_points": len(ids), "n_human_decided": len(dec),
         "human": dict(Counter(H.get(i, "U") for i in ids)),
         "model": {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()},
                   "f1_ci95_boot": boot_f1(y, p), "agree": agree, "n": len(dec),
                   "agree_pct": round(100 * agree / len(dec), 1) if dec else None,
                   "agree_ci95_exact": clopper_pearson(agree, len(dec))}}
    aid = [i for i in dec if key[i]["ai_label"] != "U"]
    aa = sum(key[i]["ai_label"] == H[i] for i in aid)
    ya = [H[i] == "L" for i in aid]; pa = [key[i]["ai_label"] == "L" for i in aid]
    ma = prf(ya, pa)
    r["ai_label"] = {"n_ai_unsure_excluded": len(dec) - len(aid), "n": len(aid), "agree": aa,
                     "agree_pct": round(100 * aa / len(aid), 1) if aid else None,
                     "agree_ci95_exact": clopper_pearson(aa, len(aid)),
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in ma.items()}}
    # over-prediction: model lake where human says not lake
    ml = [i for i in dec if key[i]["our_pred"] == "1"]
    r["model_lake_points"] = {"n": len(ml), "human_not_lake": sum(H[i] == "N" for i in ml),
                              "human_lake": sum(H[i] == "L" for i in ml),
                              "n_model_lake_human_unsure": sum(1 for i in ids if key[i]["our_pred"] == "1" and H.get(i, "U") == "U")}
    return r


def stratum_group(s):
    return s if s in ("L", "U", "B") else ("H_hard" if s.startswith("H_") else "D_reviewer_a_disagree")


def score(rows, key, mode):
    H = human_labels(rows, mode); ids = sorted(key)
    out = {"mode": mode, "human_counts": {k: list(H.values()).count(k) for k in "LNU"},
           "all": score_group(ids, H, key), "by_shelf": {}, "by_stratum_group": {}, "by_stratum": {}, "by_split": {},
           "rows": {i: {"human": H.get(i, "U"), "ai": key[i]["ai_label"], "model_pred": key[i]["our_pred"],
                        "prob": key[i]["our_prob"], "aoi": key[i]["aoi"], "stratum": key[i]["stratum"],
                        "split": key[i]["split"]} for i in ids}}
    for fld, dst, f in (("aoi", "by_shelf", lambda x: x), ("stratum", "by_stratum_group", stratum_group),
                        ("stratum", "by_stratum", lambda x: x), ("split", "by_split", lambda x: x)):
        for g in sorted({f(key[i][fld]) for i in ids}):
            out[dst][g] = score_group([i for i in ids if f(key[i][fld]) == g], H, key)
    return out


def main(argv):
    path = os.path.join(D, "spotcheck_answers.csv"); jout = None
    a = list(argv)
    if "--json" in a:
        j = a.index("--json"); jout = a[j + 1]; del a[j:j + 2]
    if a:
        path = a[0]
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    key = json.load(open(os.path.join(D, "spotcheck_key.json")))["points"]
    res = {"answers": os.path.relpath(path, ROOT), "n_rows": len(rows),
           "n_hedged": sum(is_hedged(r["note"]) for r in rows),
           "note": "Stratified sample (hard cases over-represented): NOT area-weighted accuracy. Human = the owner, non-expert, "
                   "free text interpreted by an assistant. Unsure excluded. Model = our corrected-offset U-Net at p>0.9.",
           "lenient": score(rows, key, "lenient"), "strict": score(rows, key, "strict")}
    for m in ("lenient", "strict"):
        s = res[m]; a_ = s["all"]
        print(f"[{m}] human {s['human_counts']} | model tp{a_['model']['tp']} fp{a_['model']['fp']} fn{a_['model']['fn']} "
              f"tn{a_['model']['tn']} F1 {a_['model']['f1']} CI {a_['model']['f1_ci95_boot']} agree "
              f"{a_['model']['agree']}/{a_['model']['n']} | AI agree {a_['ai_label']['agree']}/{a_['ai_label']['n']}")
        for g, v in s["by_shelf"].items():
            print(f"   {g:11s} decided {v['n_human_decided']:2d}/{v['n_points']:2d} model agree {v['model']['agree']}/{v['model']['n']}"
                  f" tp{v['model']['tp']} fp{v['model']['fp']} fn{v['model']['fn']} tn{v['model']['tn']}"
                  f" | AI agree {v['ai_label']['agree']}/{v['ai_label']['n']}")
    if jout:
        json.dump(res, open(jout, "w"), indent=1)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
