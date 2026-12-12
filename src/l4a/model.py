"""Load DLR's released S2 U-Net (UNetS2 from upstream train_unet_s2.py + released .h5 weights)."""
import importlib.util, os
import numpy as np
from . import UPSTREAM, WEIGHTS
from .tiling import grid
from .preprocess import normalize

_model = None


def load(weights=WEIGHTS):
    global _model
    if _model is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        spec = importlib.util.spec_from_file_location(
            "train_unet_s2", os.path.join(UPSTREAM, "polarlakes", "models", "train_unet_s2.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        u = m.UNetS2(input_size=(480, 480, 4), base_filters=32, dropout_rate=0.3, learning_rate=1e-3)
        u.model.load_weights(weights)
        _model = u.model
    return _model


def _run(mdl, t, batch):
    """Fixed-shape batched forward pass. Keras .predict() on varying chunk sizes retraces and grew RSS to
    >6 GB over a long Nivlisen run (OOM-killed); padding every call to (batch, 480, 480, 4) avoids that."""
    if not hasattr(mdl, "predict"):          # fake models in tests
        return mdl(t)
    out = []
    for i in range(0, len(t), batch):
        b = t[i:i + batch]
        n = len(b)
        if n < batch:
            b = np.concatenate([b, np.zeros((batch - n,) + b.shape[1:], b.dtype)])
        out.append(np.asarray(mdl.predict_on_batch(b))[:n, ..., 0])
    return np.concatenate(out)


def predict_prob(feat, batch=4, mdl=None, chunk=64):
    """feat (H, W, 4) un-normalised -> lake probability (H, W). Tiles 480/100 like upstream."""
    mdl = mdl or load()
    x = normalize(feat)
    H, W = x.shape[:2]
    nx, ny, PH, PW = grid(x.shape)
    s = 480 - 100
    pad = np.zeros((PH, PW, x.shape[2]), "float32")
    pad[:H, :W] = x
    del x
    pos = [(i * s, j * s) for i in range(nx) for j in range(ny)]
    acc = np.zeros((PH, PW), "float32")
    cnt = np.zeros((PH, PW), "float32")
    for k in range(0, len(pos), chunk):           # same result as tile_image + reassemble, less memory
        ps = pos[k:k + chunk]
        t = np.stack([pad[a:a + 480, b:b + 480] for a, b in ps])
        pr = _run(mdl, t, batch)
        for p, (a, b) in zip(pr, ps):
            acc[a:a + 480, b:b + 480] += p
            cnt[a:a + 480, b:b + 480] += 1
    return (acc / np.maximum(cnt, 1))[:H, :W], len(pos)
