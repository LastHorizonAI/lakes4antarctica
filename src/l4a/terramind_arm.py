"""TerraMind feasibility arm (Part 2, Dec 9 2026). Frozen TerraMind-1.0-tiny encoder (IBM/ESA, Apache-2.0, HF
ibm-esa-geospatial/TerraMind-1.0-tiny @ 2b5ac0a, TerraMind_v1_tiny.pt sha256 e56ea9eb...) through TerraTorch 1.2.15, CPU,
plus a light trainable conv head. Training a full model is NOT done; only the head is trained.

Band mapping (our 6 L2A bands -> TerraMind S2L2A pretrained band names, subset selected via TerraTorch `bands=`):
  B02 -> BLUE, B03 -> GREEN, B04 -> RED, B08 (10 m broad NIR) -> NIR_BROAD, B11 -> SWIR_1, B12 -> SWIR_2.
  (B8A would be NIR_NARROW; we do not have it in the caches.) Coastal, red-edge and water-vapour bands are not given.
Scaling: our caches hold BOA reflectance with the processing-baseline offset already resolved (stac.decide_offset);
  input = reflectance * 10000, then z-scored with TerraMind's published S2L2A pre-training means/stds for those 6 bands.
  ASSUMPTION: TerraMind's L2A pre-training data are offset-free DN (reflectance*1e4); not verified against TerraMesh.
Head: last encoder layer tokens (14x14x192 for a 224 patch) -> 1x1 conv 192->64, ReLU, x4 upsample, 3x3 conv 64->32, ReLU,
  x4 upsample to 224, concat the 6 normalised input bands (full-res skip), 3x3 conv 38->16, ReLU, 1x1 conv 16->1.
Inference: 224 patches, stride 160, mean of overlaps; points: centre pixel of the 224 patch centred on the point.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS_TM = ["BLUE", "GREEN", "RED", "NIR_BROAD", "SWIR_1", "SWIR_2"]
MEAN = np.array([1503.317, 1718.197, 1853.910, 3083.234, 2424.884, 1857.648], "float32")
STD = np.array([2141.107, 2038.973, 2134.138, 1871.918, 1434.261, 1334.311], "float32")
P = 224
STRIDE = 160


def encoder():
    from terratorch import BACKBONE_REGISTRY
    m = BACKBONE_REGISTRY.build("terramind_v1_tiny", pretrained=True, modalities=["S2L2A"], bands={"S2L2A": BANDS_TM})
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def norm_bands(b):
    """(..., 6) reflectance (float16/32, NaN = no data) -> (..., 6) float32 normalised, NaN -> 0."""
    x = (np.asarray(b, "float32") * 1e4 - MEAN) / STD
    x[~np.isfinite(x)] = 0
    return x


class Head(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.c1 = nn.Conv2d(dim, 64, 1); self.c2 = nn.Conv2d(64, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32 + 6, 16, 3, padding=1); self.c4 = nn.Conv2d(16, 1, 1)

    def forward(self, tok, x):          # tok (B,196,192), x (B,6,224,224) -> logits (B,224,224)
        Bn, N, D = tok.shape; g = int(N ** 0.5)
        h = tok.transpose(1, 2).reshape(Bn, D, g, g)
        h = F.relu(self.c1(h)); h = F.interpolate(h, scale_factor=4, mode="bilinear", align_corners=False)
        h = F.relu(self.c2(h)); h = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
        h = F.relu(self.c3(torch.cat([h, x], 1)))
        return self.c4(h)[:, 0]


def tokens(enc, x):
    with torch.no_grad():
        return enc(x)[-1]


class TerraMindPredictor:
    needs_bands = True

    def __init__(self, weights):
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        self.enc = encoder(); self.head = Head(); self.head.load_state_dict(torch.load(weights, map_location="cpu")); self.head.eval()

    def _patches(self, x):              # x (N,224,224,6) normalised -> prob (N,224,224)
        out = []
        for i in range(0, len(x), 16):
            t = torch.from_numpy(np.ascontiguousarray(x[i:i + 16].transpose(0, 3, 1, 2)))
            with torch.no_grad():
                out.append(torch.sigmoid(self.head(tokens(self.enc, t), t)).numpy())
        return np.concatenate(out)

    def _tta(self, x, tta):
        fl = [(), (2,), (1,), (1, 2)] if tta else [()]
        return np.mean([np.flip(self._patches(np.flip(x, f) if f else x), f) if f else self._patches(x) for f in fl], 0)

    def predict_window(self, feat, bands, tta=False):
        x = norm_bands(bands); H, W = x.shape[:2]
        PH = max(P, int(np.ceil((H - P) / STRIDE)) * STRIDE + P); PW = max(P, int(np.ceil((W - P) / STRIDE)) * STRIDE + P)
        pad = np.zeros((PH, PW, 6), "float32"); pad[:H, :W] = x; del x
        acc = np.zeros((PH, PW), "float32"); cnt = np.zeros((PH, PW), "float32")
        pos = [(a, b) for a in range(0, PH - P + 1, STRIDE) for b in range(0, PW - P + 1, STRIDE)]
        for k in range(0, len(pos), 64):
            ps = pos[k:k + 64]
            pr = self._tta(np.stack([pad[a:a + P, b:b + P] for a, b in ps]), tta)
            for p, (a, b) in zip(pr, ps):
                acc[a:a + P, b:b + P] += p; cnt[a:a + P, b:b + P] += 1
        return (acc / np.maximum(cnt, 1))[:H, :W]

    def predict_points(self, crops, bands, tta=False):
        o = (480 - P) // 2
        x = norm_bands(bands[:, o:o + P, o:o + P])
        return self._tta(x, tta)[:, P // 2, P // 2]


def load(weights):
    return TerraMindPredictor(weights)
