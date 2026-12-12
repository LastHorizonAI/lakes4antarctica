"""Chudley et al. (2026) Greenland supraglacial-water U-Net ("HydroNet", CC-BY-4.0,
github.com/trchudley/crevasse-hydrology-unet @ b11df8c, model/crevasse-hydrology-unet.keras md5 337aef45...).
The .keras file was saved by Keras 2.14; current tf-keras cannot map its weight names, so we rebuild the graph from its
config.json and copy each layer's variables by layer name (no values changed). Input: (R, G, B, NIR, SWIR16) = DN/10000
as in their example notebook (Planetary Computer L2A, no offset removal), output: water probability; their threshold 0.5.
Inference mirrors their inference_utils.run_inference (tiles, overlap, border trim, mean of overlaps)."""
import json, os, zipfile
import numpy as np
from . import ROOT
PATH = os.path.join(ROOT, "data", "weights", "chudley", "crevasse-hydrology-unet.keras")


def load(path=PATH):
    import h5py, io
    import tf_keras
    z = zipfile.ZipFile(path); cfg = z.read("config.json").decode()
    m = tf_keras.models.model_from_json(cfg)
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")["_layer_checkpoint_dependencies"]
    n = 0
    for l in m.layers:
        if l.weights:
            g = f[l.name]["vars"]; l.set_weights([g[str(i)][()] for i in range(len(g))]); n += 1
    m._n_loaded = n
    return m


def chudley_input(bands, baseline):
    """bands: (...,6) BOA reflectance [B02,B03,B04,B08,B11,B12] (offset removed). Recreate their DN/10000 input:
    for processing baseline >= 04.00 raw PC DN carry +1000, i.e. reflectance + 0.1."""
    b = bands.astype("float32"); add = 0.1 if baseline >= 4.0 else 0.0
    x = np.stack([b[..., 2], b[..., 1], b[..., 0], b[..., 3], b[..., 4]], -1) + add
    return np.nan_to_num(x, nan=0.0)


def predict(m, X, patch=1024, overlap=0.1, trim=10):
    H, W = X.shape[:2]
    if H <= patch and W <= patch:
        ph, pw = (-H) % 32, (-W) % 32
        Xp = np.pad(X, ((0, ph), (0, pw), (0, 0)))
        return m(Xp[None], training=False).numpy()[0, :H, :W, 0]
    s = int(patch * (1 - overlap)); ps = np.zeros((H, W)); pc = np.zeros((H, W), "float32")
    ys = list(range(0, max(H - patch, 0) + 1, s)); xs = list(range(0, max(W - patch, 0) + 1, s))
    if ys[-1] + patch < H: ys.append(H - patch)
    if xs[-1] + patch < W: xs.append(W - patch)
    for y0 in ys:
        for x0 in xs:
            c = X[y0:y0 + patch, x0:x0 + patch]; h, w = c.shape[:2]
            p = m(np.pad(c, ((0, patch - h), (0, patch - w), (0, 0)))[None], training=False).numpy()[0, :h, :w, 0]
            t = np.zeros((h, w), bool); t[trim:h - trim, trim:w - trim] = True
            t[:trim, :] |= y0 == 0; t[h - trim:, :] |= y0 + h >= H; t[:, :trim] |= x0 == 0; t[:, w - trim:] |= x0 + w >= W
            ps[y0:y0 + h, x0:x0 + w][t] += p[t]; pc[y0:y0 + h, x0:x0 + w][t] += 1
    return (ps / np.maximum(pc, 1)).astype("float32")
