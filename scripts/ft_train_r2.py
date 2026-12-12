"""Round-2 fine-tune of DLR's released S2 U-Net on labels v3 (CPU, one job, fine-tune only - starts from released weights).
Changes vs Step 3 (ft_train.py):
 - labels: labels/labelset_v3.csv (consensus/physics/temporal; human strict overrides on train) + dense crop masks
   (runs/2026-11-28_r2/labels_v3/dense: 1 lake, 0 not lake, 2 slush candidate -> target 0 at weight --slush_w, 255 ignore)
 - trainable: decoder (layers from the first Conv2DTranspose, lr) + the ASPP bridge / last encoder block (layers 41-53,
   lr * --enc_lr_mult); encoder blocks 1-5 stay frozen.
 - anti-drift: 2 DLR replay crops per step (was 1); teacher term (released-model prob) on the ignore pixels.
 - early stopping: val-block point BCE on v3 val labels (L/N only, AI/consensus; no human labels). Held-out never used.
Loss = BCE(point 3x3) + dense_w * BCE(dense labelled pixels) + teacher_w * BCE(A prob, ignore pixels) + mean BCE(2 replay crops).
Usage: python scripts/ft_train_r2.py --out runs/2026-11-28_r2/seed0 --seed 0"""
import argparse, csv, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, model as M  # noqa
from l4a.preprocess import normalize  # noqa
FT = os.path.join(ROOT, "runs", "2026-11-28_ft", "cache"); DENSE = os.path.join(ROOT, "runs", "2026-11-28_r2", "labels_v3", "dense")


def load_points(split):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v3.csv")))); out = []
    for r in rows:
        if r["split"] != split or r["v3_label"] not in (("L", "N", "S") if split == "train" else ("L", "N")): continue
        f = os.path.join(FT, "points", r["pid"] + ".npz"); d = os.path.join(DENSE, r["pid"] + ".npz")
        if not (os.path.exists(f) and os.path.exists(d)): continue
        out.append((f, d, {"L": 1.0, "N": 0.0, "S": 0.0}[r["v3_label"]], r["v3_label"], r["pid"]))
    return out


def aug(rng, *arrs):
    k = int(rng.integers(4)); fl = bool(rng.integers(2)); res = []
    for a in arrs:
        a = np.rot90(a, k, axes=(0, 1))
        if fl: a = a[:, ::-1]
        res.append(np.ascontiguousarray(a))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--enc_lr_mult", type=float, default=0.1)
    ap.add_argument("--teacher_w", type=float, default=0.1); ap.add_argument("--dense_w", type=float, default=0.3)
    ap.add_argument("--slush_w", type=float, default=0.5); ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import tensorflow as tf
    tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed); tf.config.threading.set_inter_op_parallelism_threads(2)
    mdl = M.load()
    first = next(i for i, l in enumerate(mdl.layers) if type(l).__name__ == "Conv2DTranspose")
    bridge = (41, first)                       # ASPP bridge = last encoder block (layers 41..53)
    for i, l in enumerate(mdl.layers): l.trainable = i >= bridge[0]
    enc_vars = [w for i, l in enumerate(mdl.layers) if bridge[0] <= i < first for w in l.trainable_weights]
    dec_vars = [w for i, l in enumerate(mdl.layers) if i >= first for w in l.trainable_weights]
    train = load_points("train"); val = load_points("val"); replay = sorted(glob.glob(os.path.join(FT, "replay", "*.npz")))
    meta = dict(args=vars(a), bridge_layers=list(bridge), trainable_params_decoder=int(sum(np.prod(w.shape) for w in dec_vars)),
                trainable_params_bridge=int(sum(np.prod(w.shape) for w in enc_vars)), total_params=int(mdl.count_params()),
                n_train_points=len(train), train_counts={k: sum(1 for t in train if t[3] == k) for k in "LNS"},
                n_val_points=len(val), val_lake=int(sum(t[2] for t in val)), n_replay_crops=len(replay), labels="labels/labelset_v3.csv")
    print(json.dumps(meta), flush=True); json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    opt_d = tf.keras.optimizers.Adam(a.lr); opt_e = tf.keras.optimizers.Adam(a.lr * a.enc_lr_mult)
    PT = np.zeros((480, 480), "float32"); PT[239:242, 239:242] = 1
    bce = lambda y, p: -(y * tf.math.log(p + 1e-7) + (1 - y) * tf.math.log(1 - p + 1e-7))
    nd, ne = len(dec_vars), len(enc_vars)

    @tf.function(reduce_retracing=True)
    def step(x, yp, mp, yd, wd, te, wt, yr, mr):
        with tf.GradientTape() as g:
            p = mdl(x, training=False)[..., 0]
            lp = tf.reduce_sum(bce(yp, p[0]) * mp) / 9.0   # 3x3 point; slush points weigh slush_w
            ld = tf.reduce_sum(bce(yd, p[0]) * wd) / tf.maximum(tf.reduce_sum(tf.cast(wd > 0, tf.float32)), 1.0)
            lt = tf.reduce_sum(bce(te, p[0]) * wt) / tf.maximum(tf.reduce_sum(wt), 1.0)
            lr_ = tf.reduce_sum(bce(yr, p[1:]) * mr) / tf.maximum(tf.reduce_sum(mr), 1.0)
            loss = lp + a.dense_w * ld + a.teacher_w * lt + lr_
        gr = g.gradient(loss, dec_vars + enc_vars)
        opt_d.apply_gradients(zip(gr[:nd], dec_vars)); opt_e.apply_gradients(zip(gr[nd:], enc_vars))
        return loss, lp, ld, lt, lr_

    @tf.function(reduce_retracing=True)
    def fwd(x): return mdl(x, training=False)[..., 0]

    def val_eval():
        ps, ys = [], []
        for i in range(0, len(val), 2):
            b = val[i:i + 2]; x = np.stack([normalize(np.load(t[0])["feat"].astype("float32")) for t in b])
            if len(b) == 1: x = np.concatenate([x, x])
            ps += list(fwd(x).numpy()[:len(b), 240, 240]); ys += [t[2] for t in b]
        ps, ys = np.clip(np.array(ps), 1e-7, 1 - 1e-7), np.array(ys)
        l = float(-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps))); pr = ps > 0.9
        tp, fp, fn = int((pr & (ys == 1)).sum()), int((pr & (ys == 0)).sum()), int((~pr & (ys == 1)).sum())
        return dict(val_bce=round(l, 5), val_f1_090=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)

    hist = [dict(val_eval(), epoch=0)]; print(json.dumps(hist[0]), flush=True)
    best = hist[0]["val_bce"]; best_ep = 0; bad = 0; t_start = time.time()
    mdl.save_weights(os.path.join(a.out, "best.weights.h5"))
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(train)); t0 = time.time(); ls = []
        n = len(order) if not a.max_steps_per_epoch else min(len(order), a.max_steps_per_epoch)
        for s, i in enumerate(order[:n]):
            f, d, y, lab, _ = train[i]; z = np.load(f); fx = z["feat"].astype("float32"); te = z["teacher"].astype("float32")
            Mk = np.load(d)["mask"]
            yd = (Mk == 1).astype("float32"); wd = np.where(Mk == 255, 0, np.where(Mk == 2, a.slush_w, 1.0)).astype("float32")
            wt = (Mk == 255).astype("float32") * np.isfinite(fx[..., 0])
            ymask = PT * (a.slush_w if lab == "S" else 1.0)
            fx, te, ymask, yd, wd, wt = aug(rng, fx, te, ymask, yd, wd, wt)
            rx, rl = [], []
            for _ in range(2):
                rz = np.load(replay[int(rng.integers(len(replay)))]); x_, l_ = aug(rng, rz["feat"].astype("float32"), rz["label"])
                rx.append(x_); rl.append(l_)
            mr = np.stack([(l_ != 255) & np.isfinite(x_[..., 0]) for x_, l_ in zip(rx, rl)]).astype("float32")
            x = np.stack([normalize(fx)] + [normalize(x_) for x_ in rx])
            out = step(x, np.full((480, 480), y, "float32") * (ymask > 0), ymask, yd, wd, te, wt,
                       np.stack([(l_ == 1).astype("float32") for l_ in rl]), mr)
            ls.append([float(v) for v in out])
            if s % 50 == 0: print(f"ep {ep} step {s}/{n} loss {np.mean(ls, 0).round(4).tolist()} {time.time() - t0:.0f}s", flush=True)
        v = val_eval(); v.update(epoch=ep, train_loss=np.mean(ls, 0).round(5).tolist(), sec=round(time.time() - t0)); hist.append(v)
        print(json.dumps(v), flush=True)
        if v["val_bce"] < best - 1e-5:
            best, best_ep, bad = v["val_bce"], ep, 0; mdl.save_weights(os.path.join(a.out, "best.weights.h5"))
        else:
            bad += 1
            if bad >= a.patience: break
        json.dump(dict(meta, history=hist, best_epoch=best_ep), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    json.dump(dict(meta, history=hist, best_epoch=best_ep, total_sec=round(time.time() - t_start)), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print("best epoch", best_ep, best, flush=True)


if __name__ == "__main__":
    main()
