"""Round-4 pilot fine-tune (CPU). IDENTICAL recipe to scripts/ft_train_r3.py (last two decoder blocks, point + dense + teacher + L2-SP + replay, lr 1e-5, replay weight 2, sp_w 0.2,
drift guard 0.01, max 6 epochs, patience 3) with two pre-declared changes (written 2026-11-29 ~00:40 PT, BEFORE any pilot model was evaluated on a test site / trusted set):
 --extra DIR [DIR..]  : add the labels-v5 pilot crops (runs/2026-11-29_r4/pilot: pilot_labels.csv + points/ + dense/) to the TRAIN set  ("pilot_2x": ~2x the training crops)
 --adapter            : REMA adapter arm: input x' = x + e @ Wad, e = 2 REMA-derived channels per pixel (local depression depth, slope; src/l4a/rema.py), Wad (2x4) zero-initialised
                        (epoch 0 == released model exactly), trained with its own Adam (lr 1e-3) + L2 0.01; replay crops get e = 0. Everything else as r3.
Held-out blocks, DLR test sites and trusted-set points are never used in training or selection.  Usage: python scripts/ft_train_r4.py --out runs/2026-11-29_r4/pilot_s0 --seed 0 --extra runs/2026-11-29_r4/pilot [--adapter]"""
import argparse, csv, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT, model as M  # noqa
from l4a.preprocess import normalize  # noqa
FT = os.path.join(ROOT, "runs", "2026-11-28_ft", "cache"); DENSE = os.path.join(ROOT, "runs", "2026-11-28_r3", "labels_v4", "dense")
LABELS = os.path.join(ROOT, "labels", "labelset_v4_s1.csv" if os.path.exists(os.path.join(ROOT, "labels", "labelset_v4_s1.csv")) else "labelset_v4.csv")


def load_points(split):
    out = []
    for r in csv.DictReader(open(LABELS)):
        lab = r["v4_label"]
        if r["split"] != split or lab not in (("L", "N", "S") if split == "train" else ("L", "N")): continue
        f = os.path.join(FT, "points", r["pid"] + ".npz"); d = os.path.join(DENSE, r["pid"] + ".npz")
        if os.path.exists(f) and os.path.exists(d): out.append((f, d, {"L": 1.0, "N": 0.0, "S": 0.0}[lab], lab, r["pid"]))
    return out


def load_extra(dirs):
    out = []
    for d in dirs:
        for r in csv.DictReader(open(os.path.join(d, "pilot_labels.csv"))):
            if r["v4_label"] not in ("L", "N", "S"): continue
            f = os.path.join(d, "points", r["pid"] + ".npz"); dd = os.path.join(d, "dense", r["pid"] + ".npz")
            if os.path.exists(f) and os.path.exists(dd): out.append((f, dd, {"L": 1.0, "N": 0.0, "S": 0.0}[r["v4_label"]], r["v4_label"], r["pid"]))
    return out


REMA_DIR = os.path.join(ROOT, "runs", "2026-11-29_r4", "rema")
def get_e(pid): 
    f = os.path.join(REMA_DIR, pid + ".npy")
    return np.load(f).astype("float32") if os.path.exists(f) else np.zeros((480, 480, 2), "float32")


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
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--close_w", type=float, default=1.0); ap.add_argument("--close_lab_w", type=float, default=0.25); ap.add_argument("--sp_w", type=float, default=0.2); ap.add_argument("--replay_w", type=float, default=2.0); ap.add_argument("--guard", type=float, default=0.01)
    ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--extra", nargs="*", default=[]); ap.add_argument("--adapter", action="store_true"); ap.add_argument("--ad_lr", type=float, default=1e-3); ap.add_argument("--ad_l2", type=float, default=0.01)
    ap.add_argument("--dense_w", type=float, default=0.3); ap.add_argument("--slush_w", type=float, default=0.5); ap.add_argument("--first_layer", type=int, default=81)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import tensorflow as tf
    tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed); tf.config.threading.set_inter_op_parallelism_threads(2)
    mdl = M.load()
    assert type(mdl.layers[a.first_layer]).__name__ == "Conv2DTranspose"
    for i, l in enumerate(mdl.layers): l.trainable = i >= a.first_layer
    tv = [w for i, l in enumerate(mdl.layers) if i >= a.first_layer for w in l.trainable_weights]; w0 = [tf.constant(w.numpy()) for w in tv]
    train = load_points("train") + load_extra(a.extra); val = load_points("val"); allrep = sorted(glob.glob(os.path.join(FT, "replay", "*.npz")))
    perm = np.random.default_rng(123).permutation(len(allrep)); rval = [allrep[i] for i in perm[:20]]; replay = [allrep[i] for i in perm[20:]]
    meta = dict(args=vars(a), labels=os.path.relpath(LABELS, ROOT), trainable_params=int(sum(np.prod(w.shape) for w in tv)), total_params=int(mdl.count_params()),
                n_train_points=len(train), train_counts={k: sum(1 for t in train if t[3] == k) for k in "LNS"}, n_val_points=len(val),
                val_lake=int(sum(t[2] for t in val)), n_replay_train=len(replay), n_replay_val=len(rval))
    print(json.dumps(meta), flush=True); json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    opt = tf.keras.optimizers.Adam(a.lr); opt_ad = tf.keras.optimizers.Adam(a.ad_lr); Wad = tf.Variable(np.zeros((2, 4), "float32"), trainable=True, name="wad"); PT = np.zeros((480, 480), "float32"); PT[239:242, 239:242] = 1
    bce = lambda y, p: -(y * tf.math.log(p + 1e-7) + (1 - y) * tf.math.log(1 - p + 1e-7))

    @tf.function(reduce_retracing=True)
    def step(x, e, yp, mp, yd, wd, te, wt, yr, mr):
        with tf.GradientTape() as g:
            p = mdl(x + tf.einsum("bhwk,kc->bhwc", e, Wad) if a.adapter else x, training=False)[..., 0]
            lp = tf.reduce_sum(bce(yp, p[0]) * mp) / 9.0
            ld = tf.reduce_sum(bce(yd, p[0]) * wd) / tf.maximum(tf.reduce_sum(tf.cast(wd > 0, tf.float32)), 1.0)
            lc = tf.reduce_sum(bce(te, p[0]) * wt) / tf.maximum(tf.reduce_sum(tf.cast(wt > 0, tf.float32)), 1.0)
            lr_ = tf.reduce_sum(bce(yr, p[1:]) * mr) / tf.maximum(tf.reduce_sum(mr), 1.0)
            lsp = tf.add_n([tf.reduce_sum(tf.square(w - v)) for w, v in zip(tv, w0)])
            loss = lp + a.dense_w * ld + lc + a.replay_w * lr_ + a.sp_w * lsp
            if a.adapter: loss += a.ad_l2 * tf.reduce_sum(tf.square(Wad))
        gr = g.gradient(loss, tv + ([Wad] if a.adapter else []))
        opt.apply_gradients(zip(gr[:len(tv)], tv))
        if a.adapter: opt_ad.apply_gradients([(gr[-1], Wad)])
        return loss, lp, ld, lc, lr_, lsp

    @tf.function(reduce_retracing=True)
    def fwd(x, e): return mdl(x + tf.einsum("bhwk,kc->bhwc", e, Wad) if a.adapter else x, training=False)[..., 0]

    def val_eval():
        ps, ys = [], []
        for i in range(0, len(val), 2):
            b = val[i:i + 2]; x = np.stack([normalize(np.load(t[0])["feat"].astype("float32")) for t in b])
            e = np.stack([get_e(t[4]) for t in b])
            if len(b) == 1: x = np.concatenate([x, x]); e = np.concatenate([e, e])
            ps += list(fwd(x, e).numpy()[:len(b), 240, 240]); ys += [t[2] for t in b]
        ps, ys = np.clip(np.array(ps), 1e-7, 1 - 1e-7), np.array(ys); pb = float(-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps))); pr = ps > 0.9
        tp, fp, fn = int((pr & (ys == 1)).sum()), int((pr & (ys == 0)).sum()), int((~pr & (ys == 1)).sum())
        rb, rtp, rfp, rfn, rn = 0.0, 0, 0, 0, 0
        for f in rval:
            z = np.load(f); x = normalize(z["feat"].astype("float32"))[None]; x = np.concatenate([x, x]); p = np.clip(fwd(x, np.zeros((2, 480, 480, 2), "float32")).numpy()[0], 1e-7, 1 - 1e-7)
            l = z["label"]; m = (l != 255) & np.isfinite(z["feat"][..., 0].astype("float32")); y = (l == 1)
            rb += float(-(y * np.log(p) + (1 - y) * np.log(1 - p))[m].sum()); rn += int(m.sum()); q = p > 0.9
            rtp += int((q & y & m).sum()); rfp += int((q & ~y & m).sum()); rfn += int((~q & y & m).sum())
        rb /= max(rn, 1)
        return dict(val_bce=round(pb, 5), val_f1_090=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn, replay_val_bce=round(rb, 5),
                    replay_val_f1_090=round(2 * rtp / max(2 * rtp + rfp + rfn, 1), 4), score=round(pb + rb, 5))

    hist = [dict(val_eval(), epoch=0)]; print(json.dumps(hist[0]), flush=True)
    best = 1e9; best_ep = 0; bad = 0; t_start = time.time()
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(train)); order = order[:a.smoke] if a.smoke else order; t0 = time.time(); ls = []
        for s, i in enumerate(order):
            f, d, y, lab, pid_ = train[i]; z = np.load(f); fx = z["feat"].astype("float32"); te = z["teacher"].astype("float32"); Mk = np.load(d)["mask"]
            yd = (Mk == 1).astype("float32"); wd = np.where(Mk == 255, 0, np.where(Mk == 2, a.slush_w, 1.0)).astype("float32")
            valid = np.isfinite(fx[..., 0]).astype("float32"); wt = valid * np.where(Mk == 255, a.close_w, a.close_lab_w).astype("float32")
            ymask = PT * (a.slush_w if lab == "S" else 1.0)
            e_tr = get_e(pid_) if a.adapter else np.zeros((480, 480, 2), "float32")
            fx, te, ymask, yd, wd, wt, e_tr = aug(rng, fx, te, ymask, yd, wd, wt, e_tr)
            rx, rl = [], []
            for _ in range(2):
                rz = np.load(replay[int(rng.integers(len(replay)))]); x_, l_ = aug(rng, rz["feat"].astype("float32"), rz["label"]); rx.append(x_); rl.append(l_)
            mr = np.stack([(l_ != 255) & np.isfinite(x_[..., 0]) for x_, l_ in zip(rx, rl)]).astype("float32")
            x = np.stack([normalize(fx)] + [normalize(x_) for x_ in rx])
            e_b = np.stack([e_tr, np.zeros_like(e_tr), np.zeros_like(e_tr)]); out = step(x, e_b, np.full((480, 480), y, "float32") * (ymask > 0), ymask, yd, wd, te, wt, np.stack([(l_ == 1).astype("float32") for l_ in rl]), mr)
            ls.append([float(v) for v in out])
            if s % 50 == 0: print(f"ep {ep} step {s}/{len(order)} loss {np.mean(ls, 0).round(4).tolist()} {time.time() - t0:.0f}s", flush=True)
        v = val_eval(); v.update(epoch=ep, train_loss=np.mean(ls, 0).round(5).tolist(), sec=round(time.time() - t0)); hist.append(v); print(json.dumps(v), flush=True)
        os.makedirs(os.path.join(a.out, "epochs"), exist_ok=True); np.savez(os.path.join(a.out, "epochs", f"ep{ep}.npz"), *[w.numpy() for w in tv], wad=Wad.numpy())
        v["guard_ok"] = bool(v["replay_val_f1_090"] >= hist[0]["replay_val_f1_090"] - a.guard)
        if v["guard_ok"] and v["score"] < best - 1e-5: best, best_ep, bad = v["score"], ep, 0
        else:
            bad += 1
            if bad >= a.patience: break
        json.dump(dict(meta, history=hist, best_epoch=best_ep), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    ok = [h for h in hist[1:] if h["guard_ok"]]
    if ok: sel = min(ok, key=lambda h: h["score"])["epoch"]; guard_failed = False
    else: sel = max(hist[1:], key=lambda h: h["replay_val_f1_090"])["epoch"]; guard_failed = True
    z = np.load(os.path.join(a.out, "epochs", f"ep{sel}.npz"))
    for i, w in enumerate(tv): w.assign(z[f"arr_{i}"])
    Wad.assign(z["wad"]); np.save(os.path.join(a.out, "adapter.npy"), Wad.numpy()); mdl.save_weights(os.path.join(a.out, "best.weights.h5"))
    json.dump(dict(meta, history=hist, selected_epoch=sel, guard_failed=guard_failed, epoch0=hist[0], total_sec=round(time.time() - t_start)), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print("selected epoch", sel, "guard_failed", guard_failed, "(epoch 0 = released model:", hist[0], ")", flush=True)


if __name__ == "__main__": main()
