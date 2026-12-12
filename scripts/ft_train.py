"""Step 3 fine-tune of DLR's released S2 U-Net (model A): decoder-only, CPU, one job at a time.

Encoder + bottleneck frozen (every layer before the first Conv2DTranspose). Each step = batch of 2: one crop around a
labelled TRAIN-block point + one DLR training-tile crop (replay). Loss = BCE(point label) on the 3x3 pixels at the point
+ 0.1 * BCE(teacher A prob) within 32 px of the point (excluding the 3x3) + BCE(DLR label) on the labelled replay pixels.
Labels: AI labels (L/N; unsure dropped) on train blocks; a confident (strict) human label overrides the AI label where
present (train blocks only). Held-out blocks never enter; val blocks only for early stopping (BCE at the point, AI labels L/N;
human labels in val blocks are NOT used).
Normalisation = DLR's MEAN/STD. Dropout off (training=False) for a deterministic, low-drift update.
Usage: python scripts/ft_train.py --cache runs/X/cache --out runs/X/seed0 --seed 0 [--epochs 10 --patience 3 --lr 1e-5]
"""
import argparse, csv, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, model as M  # noqa
from l4a.preprocess import normalize  # noqa


def load_points(cache, split, use_human=True):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v2.csv"))))
    out, info = [], dict(n_ai=0, n_human_override=0, n_human_added=0, n_no_crop=0)
    for r in rows:
        if r["split"] != split: continue
        lab = r["ai_label"]; h = r.get("human_label_strict", "") if use_human else ""
        if h in ("L", "N"):
            if lab != h: info["n_human_override" if lab in ("L", "N") else "n_human_added"] += 1
            lab = h
        if lab not in ("L", "N"): continue
        f = os.path.join(cache, "points", r["pid"] + ".npz")
        if not os.path.exists(f): info["n_no_crop"] += 1; continue
        out.append((f, 1.0 if lab == "L" else 0.0, r["pid"], bool(h in ("L", "N")))); info["n_ai"] += 1
    return out, info


def aug(rng, *arrs):
    k = int(rng.integers(4)); fl = bool(rng.integers(2))
    res = []
    for a in arrs:
        a = np.rot90(a, k, axes=(0, 1))
        if fl: a = a[:, ::-1]
        res.append(np.ascontiguousarray(a))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--teacher_w", type=float, default=0.1)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import tensorflow as tf
    tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    mdl = M.load()
    first = next(i for i, l in enumerate(mdl.layers) if type(l).__name__ == "Conv2DTranspose")
    for i, l in enumerate(mdl.layers): l.trainable = i >= first
    ntr = int(sum(np.prod(w.shape) for w in mdl.trainable_weights)); ntot = int(mdl.count_params())
    train, tinfo = load_points(a.cache, "train"); val, vinfo = load_points(a.cache, "val", use_human=False)   # early stopping on AI labels only
    replay = sorted(glob.glob(os.path.join(a.cache, "replay", "*.npz")))
    meta = dict(args=vars(a), frozen_layers=first, trainable_params=ntr, total_params=ntot, n_train_points=len(train),
                train_lake=int(sum(y for _, y, _, _ in train)), train_info=tinfo, n_val_points=len(val),
                val_lake=int(sum(y for _, y, _, _ in val)), val_info=vinfo, n_replay_crops=len(replay),
                n_train_human=sum(h for *_, h in train))
    print(json.dumps(meta), flush=True); json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    opt = tf.keras.optimizers.Adam(a.lr)
    yy, xx = np.mgrid[:480, :480]; dist = np.hypot(yy - 240, xx - 240)
    PT = np.zeros((480, 480), "float32"); PT[239:242, 239:242] = 1
    TE = ((dist <= 32) & (PT == 0)).astype("float32")
    bce = lambda y, p: -(y * tf.math.log(p + 1e-7) + (1 - y) * tf.math.log(1 - p + 1e-7))

    @tf.function(reduce_retracing=True)
    def step(x, yp, mp, tp, mt, yr, mr):
        with tf.GradientTape() as g:
            p = mdl(x, training=False)[..., 0]
            lp = tf.reduce_sum(bce(yp, p[0]) * mp) / tf.reduce_sum(mp)
            lt = tf.reduce_sum(bce(tp, p[0]) * mt) / tf.maximum(tf.reduce_sum(mt), 1.0)
            lr_ = tf.reduce_sum(bce(yr, p[1]) * mr) / tf.maximum(tf.reduce_sum(mr), 1.0)
            loss = lp + a.teacher_w * lt + lr_
        gr = g.gradient(loss, mdl.trainable_weights); opt.apply_gradients(zip(gr, mdl.trainable_weights))
        return loss, lp, lt, lr_

    @tf.function(reduce_retracing=True)
    def fwd(x): return mdl(x, training=False)[..., 0]

    def val_eval():
        ps, ys = [], []
        for i in range(0, len(val), 2):
            b = val[i:i + 2]; x = np.stack([normalize(np.load(f)["feat"].astype("float32")) for f, *_ in b])
            if len(b) == 1: x = np.concatenate([x, x])
            p = fwd(x).numpy()[:len(b), 240, 240]; ps += list(p); ys += [y for _, y, *_ in b]
        ps, ys = np.clip(np.array(ps), 1e-7, 1 - 1e-7), np.array(ys)
        l = float(-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps))); pr = ps > 0.9
        tp, fp, fn = int((pr & (ys == 1)).sum()), int((pr & (ys == 0)).sum()), int((~pr & (ys == 1)).sum())
        return dict(val_bce=round(l, 5), val_f1_090=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)

    hist = []; v0 = val_eval(); v0["epoch"] = 0; hist.append(v0); print(json.dumps(v0), flush=True)
    best = v0["val_bce"]; best_ep = 0; bad = 0; t_start = time.time()
    mdl.save_weights(os.path.join(a.out, "best.weights.h5"))   # epoch 0 = released weights (fallback)
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(train)); t0 = time.time(); ls = []
        n = len(order) if not a.max_steps_per_epoch else min(len(order), a.max_steps_per_epoch)
        for s, i in enumerate(order[:n]):
            f, y, *_ = train[i]; z = np.load(f); fx = z["feat"].astype("float32"); te = z["teacher"].astype("float32")
            rz = np.load(replay[int(rng.integers(len(replay)))]); rx = rz["feat"].astype("float32"); rl = rz["label"]
            fx, te, pt, tm = aug(rng, fx, te, PT, TE); rx, rl = aug(rng, rx, rl)
            mr = (rl != 255) & np.isfinite(rx[..., 0])
            x = np.stack([normalize(fx), normalize(rx)])
            out = step(x, np.full((480, 480), y, "float32") * pt, pt, te, tm * np.isfinite(fx[..., 0]),
                       (rl == 1).astype("float32"), mr.astype("float32"))
            ls.append([float(v) for v in out])
            if s % 50 == 0: print(f"ep {ep} step {s}/{n} loss {np.mean(ls, 0).round(4).tolist()} {time.time() - t0:.0f}s", flush=True)
        v = val_eval(); v.update(epoch=ep, train_loss=np.mean(ls, 0).round(5).tolist(), sec=round(time.time() - t0))
        hist.append(v); print(json.dumps(v), flush=True)
        if v["val_bce"] < best - 1e-5:
            best, best_ep, bad = v["val_bce"], ep, 0; mdl.save_weights(os.path.join(a.out, "best.weights.h5"))
        else:
            bad += 1
            if bad >= a.patience: break
        json.dump(dict(meta, history=hist, best_epoch=best_ep), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    json.dump(dict(meta, history=hist, best_epoch=best_ep, total_sec=round(time.time() - t_start)),
              open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print("best epoch", best_ep, best, flush=True)


if __name__ == "__main__":
    main()
