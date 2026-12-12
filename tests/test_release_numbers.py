"""Guards the headline numbers of the README: they must equal what the committed run files say."""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _readme():
    return open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()


def test_headline_table_is_current():
    import make_release_figures as m
    rows, others = m.collect()
    committed = open(os.path.join(ROOT, "results", "headline_results.md")).read()
    assert committed == m.table(rows, others), "run `python scripts/make_release_figures.py` and commit results/headline_results.md"


def test_readme_contains_every_headline_row():
    import make_release_figures as m
    rows, _ = m.collect()
    text = _readme()
    for r in rows:
        assert "%.4f" % r["f1"] in text, r["arm"]
        if r["ci95"]:
            assert "[%+.4f, %+.4f]" % tuple(r["ci95"]) in text, r["arm"]
            assert "[%+.4f, %+.4f]" % tuple(r["ci99"]) in text, r["arm"]


def test_reference_values():
    s = json.load(open(os.path.join(ROOT, "runs", "2026-12-09_DLR_released", "summary.json")))
    assert s["sets"]["paper16"]["f1"] == 0.8811
    assert s["reference_check"]["ok"] is True
    t = json.load(open(os.path.join(ROOT, "runs", "2026-12-09_DLR_tta4", "summary.json")))
    assert t["sets"]["paper16"]["f1"] == 0.8833
    tm = json.load(open(os.path.join(ROOT, "runs", "2026-12-10_TerraMind_tiny_head", "summary.json")))
    assert [round(x["f1"], 4) for x in tm["sets"]["paper16"]["seeds"]] == [0.7988, 0.8122, 0.8065]
    assert all(not g["noninferior"] for g in tm["gate"]["seeds"])


def test_readme_does_not_claim_a_win():
    text = _readme().lower()
    assert "we have not beaten dlr" in text
    assert not re.search(r"\bstate[- ]of[- ]the[- ]art\b", text)
