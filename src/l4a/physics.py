"""Published, training-free lake rules on S2 reflectance bands [B02,B03,B04,B08,B11,B12] (offset removed).
All were defined on L1C TOA reflectance; we apply them unchanged to L2A BOA (a deviation, recorded in docs).
B10 (cirrus) is not in L2A, so cirrus conditions in the cloud masks are dropped. Thresholds are the papers' values,
never tuned on our test data."""
import numpy as np
from scipy import ndimage


def _idx(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def unpack(B):
    B = B.astype("float32"); return [B[..., i] for i in range(6)]


def ndwi_ice(B): b2, b3, b4, *_ = unpack(B); return _idx(b2, b4)


def moussavi2020(B, min_px=45, min_width=6):
    """Moussavi et al. 2020 (Remote Sens. 12:134) S2: rock/seawater NDSI>0.85 & B2<0.4; cloud B11>0.1 (B10 dropped);
    lake NDWI_ice>0.18 & (B3-B4)>0.09; remove objects <45 px and objects narrower than 6 px (approximated: objects
    that vanish entirely under a 6x6 opening are removed)."""
    b2, b3, b4, b8, b11, b12 = unpack(B)
    ndsi = _idx(b3, b11)
    rock = (ndsi > 0.85) & (b2 < 0.4); cloud = b11 > 0.1
    lake = (_idx(b2, b4) > 0.18) & ((b3 - b4) > 0.09) & ~rock & ~cloud
    lake &= np.isfinite(b2)
    lab, n = ndimage.label(lake)
    if n == 0: return lake
    size = ndimage.sum(lake, lab, np.arange(1, n + 1))
    op = ndimage.binary_opening(lake, structure=np.ones((min_width, min_width), bool))
    keep_w = ndimage.maximum(op, lab, np.arange(1, n + 1)) > 0
    keep = np.r_[False, (size >= min_px) & keep_w]
    return keep[lab]


def corr2022(B):
    """Corr et al. 2022 (ESSD 14:209) Dual-NDWI S2: NDWI_GNIR>0.16 & NDWI_BR>0.18 & 0.08<(G-R)<0.40 & (B-G)>0.04;
    rock mask NDSI<0.9 & B<0.4 & G<0.4; cloud 0.6<B<0.97 & SWIR>0.11 (cirrus>0.003 dropped)."""
    b2, b3, b4, b8, b11, b12 = unpack(B)
    rock = (_idx(b3, b11) < 0.9) & (b2 < 0.4) & (b3 < 0.4)
    cloud = (b2 > 0.6) & (b2 < 0.97) & (b11 > 0.11)
    g_r = b3 - b4
    return (_idx(b3, b8) > 0.16) & (_idx(b2, b4) > 0.18) & (g_r > 0.08) & (g_r < 0.40) & ((b2 - b3) > 0.04) & ~rock & ~cloud & (b2 > 0)


def stokes2019(B):
    """Stokes et al. 2019 (Sci. Rep. 9:13823) as summarised by Corr et al. 2022 App. A Method 1: NDWI_GNIR > 0.30."""
    b2, b3, b4, b8, *_ = unpack(B); return _idx(b3, b8) > 0.30


def ndwi_ice_025(B):
    """NDWI_ice > 0.25 (Williamson et al. 2018 S2 / Arthur et al. 2020 S2 threshold)."""
    return ndwi_ice(B) > 0.25


RULES = {"moussavi2020": moussavi2020, "corr2022": corr2022, "stokes2019": stokes2019, "ndwiice025": ndwi_ice_025}
