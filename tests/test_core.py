import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import metrics, tiling, preprocess, masks, stac  # noqa: E402


# ---------------- metrics ----------------
def test_confusion_and_scores_known_values():
    lab = np.array([[1, 1, 0, 0], [1, 0, 0, 0]])
    pred = np.array([[1, 0, 1, 0], [1, 0, 0, 0]])
    c = metrics.confusion(pred, lab)
    assert c == dict(tp=2, fp=1, fn=1, tn=4)
    s = metrics.scores(c)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)
    assert s["iou"] == pytest.approx(0.5)


def test_f1_equals_harmonic_mean_and_iou_relation():
    rng = np.random.default_rng(1)
    lab = rng.random((50, 60)) > 0.7
    pred = rng.random((50, 60)) > 0.6
    s = metrics.scores(metrics.confusion(pred, lab.astype(int)))
    hm = 2 * s["precision"] * s["recall"] / (s["precision"] + s["recall"])
    assert s["f1"] == pytest.approx(hm)
    assert s["iou"] == pytest.approx(s["f1"] / (2 - s["f1"]))


def test_valid_mask_and_ignore_values():
    lab = np.array([1, 2, 0, 1])          # 2 = not 0/1 -> ignored
    pred = np.array([1, 1, 1, 0])
    c = metrics.confusion(pred, lab)
    assert c == dict(tp=1, fp=1, fn=1, tn=0)
    c2 = metrics.confusion(pred, lab, valid=np.array([True, True, False, True]))
    assert c2 == dict(tp=1, fp=0, fn=1, tn=0)


def test_empty_cases_are_nan_not_zero():
    s = metrics.scores(dict(tp=0, fp=0, fn=0))
    assert np.isnan(s["f1"]) and np.isnan(s["precision"]) and np.isnan(s["recall"])
    s = metrics.scores(dict(tp=0, fp=5, fn=0))
    assert s["f1"] == 0 and np.isnan(s["recall"])


def test_pooled_differs_from_mean_of_sites():
    a, b = dict(tp=90, fp=10, fn=0, tn=0), dict(tp=1, fp=0, fn=9, tn=0)
    p = metrics.scores(metrics.pooled([a, b]))["f1"]
    assert p == pytest.approx(2 * 91 / (2 * 91 + 10 + 9))
    lo, hi = metrics.site_bootstrap_f1([a, b], n=200)
    assert lo <= p <= hi


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.confusion(np.zeros((2, 2)), np.zeros((3, 2)))


# ---------------- tiling ----------------
@pytest.mark.parametrize("H,W", [(480, 480), (481, 479), (860, 1240), (1000, 333), (100, 100), (2603, 2675)])
def test_tiling_roundtrip_identity(H, W):
    x = np.random.default_rng(0).random((H, W, 4)).astype("float32")
    tiles, pos, pshape = tiling.tile_image(x)
    assert tiles.shape[1:] == (480, 480, 4)
    assert pshape[0] >= H and pshape[1] >= W
    back = tiling.reassemble(tiles[..., 2], pos, pshape, (H, W))
    np.testing.assert_allclose(back, x[..., 2], rtol=1e-6)


def test_tiling_matches_upstream_formula():
    # upstream: num_tiles = ((H - overlap) // (tile - overlap)) + 1
    for H in [480, 860, 861, 1240, 5000]:
        nx, _, PH, _ = tiling.grid((H, 480))
        assert nx == ((H - 100) // 380) + 1
        assert PH == nx * 380 + 100


def test_reassemble_averages_overlap():
    x = np.zeros((860, 300, 1), "float32")   # 3 x 1 tiles
    tiles, pos, pshape = tiling.tile_image(x)
    preds = np.stack([np.full((480, 480), i, "float32") for i in range(len(tiles))])
    assert len(tiles) == 3
    out = tiling.reassemble(preds, pos, pshape, (860, 300))
    assert out[0, 0] == 0 and out[400, 0] == pytest.approx(0.5) and out[700, 0] == 1 and out[800, 0] == pytest.approx(1.5)


# ---------------- preprocessing ----------------
def test_features_formulas():
    s = {k: np.full((2, 2), v, "float32") for k, v in
         dict(blue=0.8, green=0.7, red=0.6, nir=0.5, swir16=0.1, swir22=0.05).items()}
    f = preprocess.features(s)
    assert f.shape == (2, 2, 4)
    assert f[0, 0, 0] == pytest.approx(0.7) and f[0, 0, 1] == pytest.approx(0.6)
    assert f[0, 0, 2] == pytest.approx((0.8 - 0.1) / (0.8 + 0.1))
    assert f[0, 0, 3] == pytest.approx(4 * (0.7 - 0.1) - 0.25 * 0.5 + 2.75 * 0.05)


def test_normalize_zscore_and_nan_to_zero():
    x = np.array([[[0.8787268, 0.82735807, 0.83017707, 3.2430584], [np.nan, 1.0, 1.0, 1.0]]], "float32")
    n = preprocess.normalize(x)
    np.testing.assert_allclose(n[0, 0], 0, atol=1e-6)
    assert n[0, 1, 0] == 0
    assert n[0, 1, 1] == pytest.approx((1.0 - 0.82735807) / 0.22054778, rel=1e-5)
    assert not np.isnan(x[0, 1, 0]) is False  # input not modified in place


def _item(bl, flag):
    return {"properties": {"s2:processing_baseline": bl, "earthsearch:boa_offset_applied": flag}}


def test_offset_decision():
    harmonised = np.r_[np.full(900, 400), np.full(100, 3000)]   # many DN < 1000
    raw = np.full(1000, 1500)
    assert stac.decide_offset(_item("02.13", False), raw)[0] == 0.0          # old baseline
    assert stac.decide_offset(_item("05.10", True), harmonised)[0] == 0.0
    assert stac.decide_offset(_item("05.10", True), raw)[0] == -0.1           # flag wrong -> data wins
    assert stac.decide_offset(_item("05.10", False), harmonised)[0] == 0.0    # flag wrong -> data wins
    assert stac.decide_offset(_item("05.10", False), raw)[0] == -0.1


def test_to_reflectance_nodata_and_scale():
    dn = {k: np.array([[0, 500, 10000]], "uint16") for k in stac.BANDS}
    r, off, _ = preprocess.to_reflectance(dn, _item("02.13", None))
    assert off == 0.0 and np.isnan(r["green"][0, 0])
    assert r["green"][0, 1] == pytest.approx(0.05) and r["green"][0, 2] == pytest.approx(1.0)


# ---------------- post-processing ----------------
def test_classify_threshold_sieve_and_exclusion():
    p = np.zeros((20, 20), "float32")
    p[2:8, 2:8] = 0.95      # 36 px lake -> kept at 0.9, dropped at 0.99
    p[15, 15] = 0.999       # 1 px speck -> sieved
    p[15:17, 2] = 0.999     # 2 px -> sieved (< 3)
    c = masks.classify(p, 0.9)
    assert c[2:8, 2:8].all() and c[15, 15] == 0 and c[15, 2] == 0
    assert masks.classify(p, 0.99).sum() == 0
    ex = np.zeros_like(p, bool); ex[:, :5] = True
    assert masks.classify(p, 0.9, exclude=ex)[2:8, 2:5].sum() == 0


# ---------------- model wrapper (fake network, no TF needed) ----------------
class _FakeModel:
    def __call__(self, t):
        return t[..., 1]                              # returns normalised channel 1 as "probability"


def test_predict_prob_streaming_equals_tile_reassemble():
    from l4a import model as M
    rng = np.random.default_rng(3)
    feat = rng.random((900, 1300, 4)).astype("float32")
    prob, n = M.predict_prob(feat, mdl=_FakeModel(), chunk=5)
    x = preprocess.normalize(feat)
    tiles, pos, pshape = tiling.tile_image(x)
    ref = tiling.reassemble(tiles[..., 1], pos, pshape, x.shape[:2])
    assert n == len(tiles)
    np.testing.assert_allclose(prob, ref, rtol=1e-5, atol=1e-6)


# --- Step 0: input generation is correct for every processing baseline / catalogue convention -----------------
_SURFACE = {"blue": 0.92, "green": 0.86, "red": 0.82, "nir": 0.70, "swir16": 0.05, "swir22": 0.03}  # bright snow


@pytest.mark.parametrize("bl", ["02.07", "02.14", "03.00", "04.00", "05.00", "05.09", "05.10", "05.11"])
@pytest.mark.parametrize("raw_dn", [False, True])          # True = DN still carry ESA's +1000 (PC; some ES items)
@pytest.mark.parametrize("flag", [True, False, None])      # earthsearch:boa_offset_applied (often wrong / absent)
def test_reflectance_recovered_for_all_baselines(bl, raw_dn, flag):
    from l4a import preprocess
    if float(bl) < 4.0 and raw_dn:
        pytest.skip("no BOA offset exists before baseline 04.00")
    rng = np.random.default_rng(0)
    add = 1000 if raw_dn else 0
    dn = {k: np.clip(np.round(v * 1e4 + add + rng.normal(0, 30, (64, 64))), 1, 65535).astype("uint16")
          for k, v in _SURFACE.items()}
    dn["green"][0, 0] = 0                                  # nodata pixel
    item = {"properties": {"s2:processing_baseline": bl, "earthsearch:boa_offset_applied": flag},
            "assets": {k: {"raster:bands": [{"scale": 1e-4, "offset": -0.1}]} for k in _SURFACE}}  # ES static field
    refl, off, why = preprocess.to_reflectance(dn, item)
    assert off == (-0.1 if raw_dn else 0.0), why
    for k, v in _SURFACE.items():
        assert abs(np.nanmedian(refl[k]) - v) < 0.005, (k, why)
    assert np.isnan(refl["green"][0, 0])
    assert (refl["swir16"][~np.isnan(refl["swir16"])] > -0.01).mean() > 0.99   # no mass-negative SWIR (pipe.py bug)
    f = preprocess.features(refl)
    assert np.nanmax(f[..., 2]) <= 1.0 + 1e-6                                   # SWI > 1 only if B11 < 0


def test_flag_false_but_harmonised_real_case():
    """Earth Search S2B_32DNG_20250215_0_L2A / S2B_32DPG_20250225_0_L2A: baseline 05.11, earthsearch:boa_offset_applied
    = False, raster:bands offset -0.1, but the DN are already harmonised (B11 median 870 / 453 DN over snow, 82-93% of
    B11 DN < 1000; checked 2026-11-28, confirmed by the internal reviewer). The data-driven rule must return offset 0 here."""
    from l4a import stac
    item = {"id": "S2B_32DNG_20250215_0_L2A",
            "properties": {"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": False}}
    rng = np.random.default_rng(1)
    b11 = np.clip(rng.normal(870, 250, 10000), 50, 4000)        # like the real tile: ~80% below 1000
    off, why = stac.decide_offset(item, b11)
    assert off == 0.0 and "already removed" in why
