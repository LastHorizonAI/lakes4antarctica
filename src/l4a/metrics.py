"""Pixel-level confusion counts and lake-class metrics (lake = 1)."""
import numpy as np


def confusion(pred, label, valid=None):
    """Return dict(tp, fp, fn, tn) for binary arrays. `valid` (bool) restricts the pixels counted."""
    pred = np.asarray(pred).astype(bool)
    label = np.asarray(label)
    if pred.shape != label.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {label.shape}")
    v = np.ones(label.shape, bool) if valid is None else np.asarray(valid, bool)
    lab = label == 1
    neg = label == 0
    return dict(tp=int((pred & lab & v).sum()), fp=int((pred & neg & v).sum()),
                fn=int((~pred & lab & v).sum()), tn=int((~pred & neg & v).sum()))


def scores(c):
    """Precision (= user's accuracy), recall (= producer's accuracy), F1, IoU from counts.
    Undefined ratios are returned as NaN (never silently 0), except F1/IoU which are 0 when tp == 0
    and there is something to find or something predicted."""
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    if tp + fp + fn == 0:
        f1 = iou = float("nan")
    else:
        f1 = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
    return dict(precision=prec, recall=rec, f1=f1, iou=iou)


def pooled(counts):
    """Pool counts over sites (the paper's 'all scenes combined' total metric)."""
    tot = dict(tp=0, fp=0, fn=0, tn=0)
    for c in counts:
        for k in tot:
            tot[k] += int(c.get(k, 0))
    return tot


def site_bootstrap_f1(counts, n=2000, seed=0):
    """95% percentile interval of pooled F1 when resampling sites with replacement."""
    rng = np.random.default_rng(seed)
    counts = list(counts)
    if not counts:
        return [float("nan"), float("nan")]
    fs = []
    for _ in range(n):
        idx = rng.integers(0, len(counts), len(counts))
        fs.append(scores(pooled([counts[i] for i in idx]))["f1"])
    return [float(np.nanpercentile(fs, 2.5)), float(np.nanpercentile(fs, 97.5))]
