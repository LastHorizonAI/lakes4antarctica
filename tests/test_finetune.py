"""Step 3 fine-tune helpers (no TF, no network)."""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ft_cache, ft_compare, ft_train

def test_crop_at_centre_and_padding():
    a = np.arange(1000 * 1000, dtype="float32").reshape(1000, 1000, 1)
    c = ft_cache.crop_at(a, 500, 600); assert c.shape == (480, 480, 1) and c[240, 240, 0] == a[500, 600, 0]
    e = ft_cache.crop_at(a, 10, 10); assert np.isnan(e[0, 0, 0]) and e[240, 240, 0] == a[10, 10, 0]

def test_aug_moves_point_mask_with_image():
    rng = np.random.default_rng(1); img = np.zeros((480, 480, 1)); img[239:242, 239:242] = 1
    m = img[..., 0].copy()
    for _ in range(8):
        i2, m2 = ft_train.aug(rng, img, m); assert np.array_equal(i2[..., 0] > 0, m2 > 0)

def test_verdict_and_paired_points():
    assert ft_compare.verdict([0.01, 0.05]) == "better" and ft_compare.verdict([-0.02, 0.03]) == "no detectable difference"
    assert ft_compare.verdict([-0.05, -0.01]) == "worse"
    pids = [f"p{i}" for i in range(40)]; y = [i % 2 == 0 for i in range(40)]; bl = [f"b{i // 4}" for i in range(40)]
    pA = {p: (0.95 if yy else 0.1) for p, yy in zip(pids, y)}
    r = ft_compare.paired_points(pids, y, bl, pA, [pA, pA])
    assert r["A_f1"] == 1.0 and r["seeds"][0]["diff"] == 0 and r["seeds"][0]["diff_ci95"] == [0.0, 0.0]

def test_paired_sites_identical_models_zero_diff():
    c = {s: dict(tp=10 + i, fp=2, fn=3) for i, s in enumerate("abcd")}
    r = ft_compare.paired_sites(c, [c], list("abcd"))
    assert r["seeds"][0]["diff"] == 0 and r["seeds"][0]["verdict"] == "no detectable difference"

def test_split_frozen_sha256():
    import hashlib
    h = hashlib.sha256(open(os.path.join(ROOT, "labels", "split_v1.json"), "rb").read()).hexdigest()
    assert h == "f349708a29fbacf4d15f377c6d472fff80fafc6c300545f882520d08ca1bff58"

def test_train_labels_rules(tmp_path):
    """Train = train blocks only (AI L/N + strict human override); val = AI labels only; held-out never loaded."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))))
    (tmp_path / "points").mkdir()
    for r in rows: (tmp_path / "points" / (r["pid"] + ".npz")).write_bytes(b"")
    tr, _ = ft_train.load_points(str(tmp_path), "train"); va, _ = ft_train.load_points(str(tmp_path), "val", use_human=False)
    split = {r["pid"]: r["split"] for r in rows}; byid = {r["pid"]: r for r in rows}
    assert all(split[p] == "train" for _, _, p, _ in tr) and all(split[p] == "val" for _, _, p, _ in va)
    assert not any(h for *_, h in va)
    for _, y, p, h in va: assert byid[p]["ai_label"] == ("L" if y else "N")
    for _, y, p, h in tr:
        want = byid[p]["human_label_strict"] if h else byid[p]["ai_label"]
        assert want == ("L" if y else "N")
