import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import physics  # noqa


def _px(b2, b3, b4, b8=0.05, b11=0.01, b12=0.01, shape=(60, 60)):
    B = np.zeros(shape + (6,), "float32"); B[...] = [b2, b3, b4, b8, b11, b12]; return B


def test_lake_vs_snow_vs_slush():
    lake = _px(0.45, 0.30, 0.12, 0.08)      # deep blue: NDWI_ice 0.58, G-R 0.18
    snow = _px(0.85, 0.83, 0.80, 0.75)
    slush = _px(0.60, 0.55, 0.45, 0.35)      # NDWI_ice 0.14, G-R 0.10
    for f in (physics.moussavi2020, physics.ndwi_ice_025):
        assert f(lake).all() and not f(snow).any() and not f(slush).any()


def test_moussavi_size_and_width_filter():
    B = _px(0.85, 0.83, 0.80, 0.75, shape=(80, 80))
    B[10:16, 10:16] = [0.45, 0.30, 0.12, 0.08, 0.01, 0.01]   # 36 px < 45 -> removed
    B[40:43, 5:75] = [0.45, 0.30, 0.12, 0.08, 0.01, 0.01]    # 3 px wide stream -> removed
    B[50:70, 50:70] = [0.45, 0.30, 0.12, 0.08, 0.01, 0.01]   # 20x20 lake -> kept
    m = physics.moussavi2020(B)
    assert not m[10:16, 10:16].any() and not m[40:43, 5:40].any() and m[50:70, 50:70].all()


def test_cloud_masked():
    c = _px(0.45, 0.30, 0.12, 0.08, b11=0.3)
    assert not physics.moussavi2020(c).any()
