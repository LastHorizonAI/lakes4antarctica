"""labels/labelset_v2.csv = labelset_v1.csv + the owner's 50-point spot check (2026-11-28). v1 is never modified.
Adds: human_label (lenient: as interpreted by the assistant, hedged '?' guesses kept), human_label_strict (hedged -> U),
human_hedged, human_note (the owner's exact words + interpretation), human_labeller, spotcheck_id. Labels are L/N/U."""
import csv, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_spotcheck_v1 import norm, is_hedged
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); L = os.path.join(ROOT, "labels")
D = os.path.join(ROOT, "spotcheck", "2026-11-28")
ANS = os.path.join(D, "spotcheck_answers.csv")
key = json.load(open(os.path.join(D, "spotcheck_key.json")))["points"]
ans = {r["id"]: r for r in csv.DictReader(open(ANS, encoding="utf-8"))}
by_pid = {key[i]["pid"]: i for i in key}
rows = list(csv.DictReader(open(os.path.join(L, "labelset_v1.csv"))))
WHO = "the owner (human, non-expert; free text interpreted by the assistant 2026-11-28)"
out = []
for r in rows:
    r = dict(r); sid = by_pid.get(r["pid"])
    if sid:
        a = ans[sid]; h = norm(a["human_label"]); hed = is_hedged(a["note"])
        r.update(human_label=h, human_label_strict="U" if hed else h, human_hedged=int(hed), human_note=a["note"],
                 human_labeller=WHO, spotcheck_id=sid)
    else:
        r.update(human_label="", human_label_strict="", human_hedged="", human_note="", human_labeller="", spotcheck_id="")
    out.append(r)
p = os.path.join(L, "labelset_v2.csv")
if os.path.exists(p) and "--force" not in sys.argv: sys.exit("labelset_v2.csv exists (use --force to rebuild)")
with open(p, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
prov = {"version": "labelset_v2", "base": "labelset_v1.csv", "base_sha256": hashlib.sha256(open(os.path.join(L, "labelset_v1.csv"), "rb").read()).hexdigest(),
        "answers": "spotcheck/2026-11-28/spotcheck_answers.csv", "answers_sha256": hashlib.sha256(open(ANS, "rb").read()).hexdigest(),
        "answers_original_free_text": "spotcheck/2026-11-28/spotcheck_answers.orig.csv",
        "n_points": len(out), "n_human": sum(1 for r in out if r["human_label"]),
        "human_lenient": {k: sum(r["human_label"] == k for r in out) for k in "LNU"},
        "human_strict": {k: sum(r["human_label_strict"] == k for r in out) for k in "LNU"},
        "rule": "human_label = lenient (hedged single guesses kept); human_label_strict = hedged -> U. Training uses only "
                "confident (strict L/N) human labels in TRAIN blocks; human labels in heldout blocks are evaluation only.",
        "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
json.dump(prov, open(os.path.join(L, "labelset_v2.provenance.json"), "w"), indent=1); print(prov)
