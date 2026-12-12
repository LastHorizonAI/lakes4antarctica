"""Last Horizon wrapper around DLR's PolarLakes / Koehler et al. (2026) Sentinel-2 U-Net.

Upstream code: Zenodo doi:10.5281/zenodo.17467230 (polarlakes-main.zip, git commit
d7df56b24c8a49e60c62cb0f0274568f35d907e4, MIT licence in repo). This package re-implements the
upstream inference chain so it can read cloud-optimised GeoTIFF windows instead of local SAFE folders.
"""
import os as _os
_os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # TF>=2.16: load the Keras-2 .h5 model with tf-keras (no-op on TF 2.14)
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM = os.path.join(ROOT, "upstream", "polarlakes")
WEIGHTS = os.path.join(ROOT, "data", "weights", "model_I090_4L_V29_11_E50.25-0.06.h5")
COASTLINE = os.path.join(UPSTREAM, "polarlakes", "data", "shp", "2020-03-16_corrected_coastline_2018_poly.shp")
