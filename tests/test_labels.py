"""Label-set / split / spot-check integrity (no network, no TF)."""
import csv, hashlib, json, os
import pytest
ROOT = os.path.join(os.path.dirname(__file__), "..")
L = os.path.join(ROOT, "labels")

def test_split_hash_frozen():
    want = open(os.path.join(L, "split_v1.json.sha256")).read().split()[0]
    assert hashlib.sha256(open(os.path.join(L, "split_v1.json"), "rb").read()).hexdigest() == want

def test_labelset_consistent_with_split():
    sp = json.load(open(os.path.join(L, "split_v1.json")))["blocks"]
    rows = list(csv.DictReader(open(os.path.join(L, "labelset_v1.csv"))))
    assert len({r["pid"] for r in rows}) == len(rows) == 902
    mine = [r for r in rows if r["source"] == "model_v1"]
    assert len(mine) == 602 and all(r["split"] != "excluded_testsite" for r in mine)

    assert all(r["ai_label"] in ("L", "N", "U") for r in rows)
    for r in mine:
        if r["block"] in sp: assert sp[r["block"]]["split"] == r["split"]

def test_spotcheck_pack():
    if not os.path.isdir(os.path.join(ROOT, "spotcheck", "2026-11-28")):
        pytest.skip("spot-check pack not included in this copy")
    D = os.path.join(ROOT, "spotcheck", "2026-11-28")
    rows = list(csv.DictReader(open(os.path.join(D, "spotcheck_answers.csv"))))
    assert len(rows) == 50 and list(rows[0].keys()) == ["id", "shelf", "date", "lon", "lat", "ai_label", "human_label", "note"]
    assert {r["shelf"] for r in rows} == {"Nivlisen", "Riiser", "Baudouin"}
    key = json.load(open(os.path.join(D, "spotcheck_key.json")))["points"]
    assert set(key) == {r["id"] for r in rows}
    assert all(key[r["id"]]["date"] == r["date"] and key[r["id"]]["shelf"] == r["shelf"] for r in rows)
    assert os.path.getsize(os.path.join(D, "spotcheck_sheet.png")) > 100000
