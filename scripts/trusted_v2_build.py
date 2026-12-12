"""Trusted test set v2, stage BUILD (rules: labels/trusted_v2/RULES.md, fixed before scoring). Reads runs/2026-11-29_r4/trusted_v2/cands.jsonl (new points) + labels/trusted_v1/points.csv (v1).
Writes labels/trusted_v2/{points.csv,tricky.csv,expert_check.csv,stats.json}. Usage: python scripts/trusted_v2_build.py"""
import csv, json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, melt  # noqa
OUT = os.path.join(ROOT, "labels", "trusted_v2"); C2 = os.path.join(ROOT, "runs/2026-11-29_r4/trusted_v2/cands.jsonl")
sp = json.load(open(os.path.join(ROOT, "labels/split_v1.json")))["blocks"]
hb = [(k, b["aoi"], b["bounds3031"]) for k, b in sp.items() if b["split"] == "heldout"]
def block_of(x, y, aoi):
    for k, a, b in hb:
        if a == aoi and b[0] <= x < b[2] and b[1] <= y < b[3]: return k
    return None
def multi_ok(votes, want):
    v = [m for m in votes if m in ("WATER", "DRY", "MIXED")]
    return (len(v) >= 1 and all(m == want for m in v), len(v))
def decide(phys, multi, pl, tuck, melt_d, ls, s1c, use_pl, v1=False):
    """returns (label L/N/None, reason)"""
    if phys not in ("WATER", "DRY"): return None, f"phys_{phys}"
    want = "WATER" if phys == "WATER" else "DRY"; ok, n = multi_ok(multi, want)
    if n == 0: return None, "no_valid_multi"
    if not ok: return None, "multi_disagree"
    if use_pl and pl is not None:
        valid = [c for c in pl if c >= 0]
        if len(valid) < 2: return None, "pl_lt2_periods"
        if want == "WATER" and not sum(c >= 5 for c in valid) >= 2: return None, "pl_not_lake"
        if want == "DRY" and any(c > 0 for c in valid): return None, "pl_has_lake"
    if tuck is not None:
        if want == "WATER" and not tuck["near_any"]: return None, "tuckett_no_meltwater"
        if want == "DRY" and tuck["far_any"]: return None, "tuckett_meltwater"
    # melt flag is informational only (amendment 2026-11-29, see RULES.md): it vetoed 5/19 v1 lakes that PHYS+MULTI+PL all confirm (25 km flags miss small melt events)
    if ls in ("WATER", "DRY") and ls != want: return None, "landsat_disagree"
    if s1c is not None:
        if want == "WATER" and s1c > 2.0: return None, "s1_veto"
        if want == "DRY" and s1c < -4.0: return None, "s1_veto"
    return ("L" if want == "WATER" else "N"), ""
rows = []
LS4 = {r["pid"]: r for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv")))}
for r in csv.DictReader(open(os.path.join(ROOT, "labels/trusted_v1/points.csv"))):
    l4 = LS4[r["pid"]]; multi = r["multi"].split(",") if r["multi"] else []; s1c = float(r["s1_contrast_db"]) if r["s1_contrast_db"] not in ("", "NA") else None
    pl = None
    if r["pl_counts"] and r["season"] == "2023-24":
        try: pl = json.loads(r["pl_counts"])
        except ValueError: pl = None
    md = melt.melt_days(float(l4["lon"]), float(l4["lat"]), r["date"], 60)
    full, why = decide(r["phys"], multi, pl, None, md, None, s1c, True); nopl, why2 = decide(r["phys"], multi, None, None, md, None, s1c, False)
    if r["trusted"] in ("L", "N") and full is None: full = r["trusted"]  # keep the v1 decision (v1 PL logic differs slightly from the generic one)
    rows.append(dict(pid=r["pid"], source="v1", aoi=r["aoi"], season=r["season"], date=r["date"], block=r["block"], label_full=full or "", label_noPL=nopl or "", reason=why or why2, phys=r["phys"], melt_days60=md, n_multi=len(multi)))
if os.path.exists(C2):
    for l in open(C2):
        c = json.loads(l)
        if "error" in c: continue
        blk = block_of(c["x3031"], c["y3031"], c["aoi"]); multi = [m["vote"] for m in c["multi"]]; ls = c["ls"]["vote"]
        full, why = decide(c["phys"], multi, c["pl"], c["tuck"], c["melt_days60"], ls, None, True); nopl, why2 = decide(c["phys"], multi, None, c["tuck"], c["melt_days60"], ls, None, False)
        rows.append(dict(pid=c["pid"], source="v2new", aoi=c["aoi"], season=c["season"], date=c["date"], block=blk, label_full=full or "", label_noPL=nopl or "", reason=why or why2, phys=c["phys"], melt_days60=c["melt_days60"], n_multi=len(multi)))
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "points.csv"), "w", newline="") as o:
    w = csv.DictWriter(o, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
tr = [r for r in rows if not r["label_full"] and not r["label_noPL"]]
with open(os.path.join(OUT, "tricky.csv"), "w", newline="") as o:
    w = csv.DictWriter(o, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(tr)
dis = [r for r in tr if any(k in r["reason"] for k in ("disagree", "pl_", "tuckett", "melt"))]; rng = np.random.default_rng(20261129); pick = rng.permutation(len(dis))[:50]
with open(os.path.join(OUT, "expert_check.csv"), "w", newline="") as o:
    w = csv.DictWriter(o, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows([dis[i] for i in pick])
st = {}
for src in ("v1", "v2new"):
    for var in ("label_full", "label_noPL"):
        st[f"{src}_{var}"] = dict(collections.Counter((r["aoi"], r[var] or "-") for r in rows if r["source"] == src))
        st[f"{src}_{var}"] = {f"{k[0]}|{k[1]}": v for k, v in st[f"{src}_{var}"].items()}
st.update(n_total=len(rows), n_full=sum(bool(r["label_full"]) for r in rows), n_full_lake=sum(r["label_full"] == "L" for r in rows), n_noPL=sum(bool(r["label_noPL"]) for r in rows), n_noPL_lake=sum(r["label_noPL"] == "L" for r in rows), n_tricky=len(tr), reasons=dict(collections.Counter(r["reason"] for r in rows if r["reason"])))
json.dump(st, open(os.path.join(OUT, "stats.json"), "w"), indent=1); print(json.dumps({k: v for k, v in st.items() if k.startswith("n_") or k == "reasons"}, indent=1))
