"""Harness tests. The two reproduction tests read the committed run outputs (cached counts), no inference needed."""
import glob, json, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import harness as H  # noqa: E402

ROOT = H.ROOT


def _run(suffix):
    c = sorted(d for d in glob.glob(os.path.join(ROOT, "runs", f"*_{suffix}")) if os.path.exists(os.path.join(d, "per_site.jsonl")))
    if not c:
        pytest.skip(f"no runs/*_{suffix} yet")
    return c[-1]


def _paper16_f1(run):
    R = H.load_run(run)
    c = R["sites"][0]
    assert all(s in c for s in H.PAPER_SITES), "all 16 paper sites must be scored"
    return H.pooled_set(c, H.PAPER_SITES)["f1"]


def test_dlr_released_reproduces_08811():
    assert round(_paper16_f1(_run("DLR_released")), 4) == 0.8811


def test_tta4_reproduces_08833():
    assert round(_paper16_f1(_run("DLR_tta4")), 4) == 0.8833


def test_label_pixels_match_round2_reference():
    """Same DLR test masks: lake pixels (tp+fn) per site equal the Nov-28 env312 run."""
    old = {json.loads(l)["site"]: json.loads(l)["counts"] for l in open(os.path.join(ROOT, "runs/2026-11-28_env312_full_testset/per_site.jsonl"))}
    new = H.load_run(_run("DLR_released"))["sites"][0]
    for s in H.PAPER_SITES:
        a, b = old[s]["thr0.9_oceanTrue"], new[s][H.MAIN]
        assert a["tp"] + a["fn"] == b["tp"] + b["fn"], s


def test_point_sets_disjoint_rules():
    ho, un = H.point_rows("heldout"), H.point_rows("unseen")
    assert ho and un
    assert all(r["aoi"] != "Riiser" for r in ho) and all(r["aoi"] == "Riiser" for r in un)
    assert not ({r["pid"] for r in ho} & {r["pid"] for r in un})
    assert all(r["label"] in ("L", "N") for r in ho + un + H.point_rows("trusted"))
    assert not any(s.startswith("Riiser") for s in H.PAPER_SITES)   # no paper16 site on the unseen shelf


def test_paired_bootstrap_identical_arm_is_zero():
    rng = np.random.default_rng(0)
    c = {s: {H.MAIN: dict(tp=int(rng.integers(100, 900)), fp=int(rng.integers(10, 200)), fn=int(rng.integers(10, 200)), tn=1)} for s in H.PAPER_SITES}
    r = H.paired_sites([c], c)
    assert r["diff"] == 0 and r["ci"]["95"] == [0.0, 0.0] and r["verdict95"] == "no detectable difference"
    better = {s: {H.MAIN: dict(tp=v[H.MAIN]["tp"] + 50, fp=v[H.MAIN]["fp"], fn=max(v[H.MAIN]["fn"] - 50, 0), tn=1)} for s, v in c.items()}
    assert H.paired_sites([better], c)["verdict95"] == "better"


def test_point_block_bootstrap():
    rows = [dict(pid=f"p{i}", label="L" if i % 3 == 0 else "N", block=f"b{i // 4}") for i in range(80)]
    ref = {r["pid"]: (0.95 if r["label"] == "L" else 0.1) for r in rows}
    r = H.paired_points(rows, [ref], ref)
    assert r["n_units"] == 20 and r["diff"] == 0 and r["ref_f1"] == 1.0


def test_tta_with_symmetric_fake_predictor_is_identity():
    class Fake:
        def tiles(self, t):            # depends only on the pixel itself -> flip-equivariant
            return 1 / (1 + np.exp(-t[..., 0]))
    feat = np.random.default_rng(1).random((700, 900, 4)).astype("float32")
    p0 = H.predict_site(Fake(), feat, tta=False)
    for mode in ("image", "tile"):
        assert np.allclose(H.predict_site(Fake(), feat, tta=True, tta_mode=mode), p0, atol=1e-6)


def test_frozen_guard_passes_and_detects_change(tmp_path, monkeypatch):
    if not os.path.exists(H.FROZEN_MANIFEST):
        pytest.skip("no frozen manifest")
    if not os.path.exists(H.WEIGHTS):
        pytest.skip("DLR data not downloaded yet (run: make data)")
    assert len(H.guard()) == 64
    f = tmp_path / "w.h5"; f.write_bytes(b"x")
    monkeypatch.setattr(H, "WEIGHTS", str(f))
    with pytest.raises(SystemExit):
        H.guard()
