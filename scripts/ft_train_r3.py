"""Round-3 fine-tune of DLR's released S2 U-Net (CPU; starts from the released weights; no training from scratch).
PRE-DECLARED design (written before any r3 model was evaluated on the test sites):
 - trainable: ONLY the last two decoder blocks (layers >= conv2d_transpose_3, index 81..99, 189,857 params); everything else frozen
 - labels: labels/labelset_v4.csv (multi-date + physics agreement; dense masks runs/2026-11-28_r3/labels_v4/dense) after the S1 filter
   (labels/labelset_v4_s1.csv if present)
 - stay-close-to-DLR penalties: (a) cross-entropy to the released model's probability (teacher) on EVERY valid pixel of the point crop
   (weight --close_w on ignore pixels, --close_lab_w on labelled pixels so labels can still move it), (b) L2-SP weight penalty to the
   released weights (--sp_w), (c) 2 replay crops per step from DLR's own training tiles (88 of 108; 20 are kept as replay-val)
 - checkpoint selection: lowest (val-point BCE + replay-val BCE) over epochs >= 1 (epoch 0 = the released model is reported, never selected);
   patience 3. Held-out blocks and the DLR test sites are never used in training or selection.
Loss = point(3x3) BCE + dense_w*dense BCE + close terms + mean replay BCE + sp_w*||w-w0||^2.
AMENDMENT (2026-11-28 20:40 PT, BEFORE any r3 model was evaluated on a test site): a first seed-0 run (lr 2e-5, replay weight 1, sp_w 0.05, selection by
 score only) showed after epoch 1 that val-point BCE improved (0.231 -> 0.152) while replay-val F1 on DLR-style labels fell 0.894 -> 0.850, i.e. the
 drift pattern that sank rounds 1-2. That run was aborted (kept in runs/2026-11-28_r3/aborted_run1). Final design: lr 1e-5, replay weight 2, sp_w 0.2,
 per-epoch snapshots of the trainable weights, and a DRIFT GUARD in checkpoint selection: among epochs >= 1 whose replay-val F1@0.9 >= epoch-0 F1 - 0.01,
 take the lowest score; if no epoch passes, take the epoch with the highest replay-val F1 and flag guard_failed. Max 6 epochs, patience 3.
Usage: python scripts/ft_train_r3.py --out runs/2026-11-28_r3/seed0 --seed 0"""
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
    ap.add_argument("--dense_w", type=float, default=0.3); ap.add_argument("--slush_w", type=float, default=0.5); ap.add_argument("--first_layer", type=int, default=81)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import tensorflow as tf
    tf.random.set_seed(a.seed); rng = np.random.default_rng(a.seed); tf.config.threading.set_inter_op_parallelism_threads(2)
    mdl = M.load()
    assert type(mdl.layers[a.first_layer]).__name__ == "Conv2DTranspose"
    for i, l in enumerate(mdl.layers): l.trainable = i >= a.first_layer
    tv = [w for i, l in enumerate(mdl.layers) if i >= a.first_layer for w in l.trainable_weights]; w0 = [tf.constant(w.numpy()) for w in tv]
    train = load_points("train"); val = load_points("val"); allrep = sorted(glob.glob(os.path.join(FT, "replay", "*.npz")))
    perm = np.random.default_rng(123).permutation(len(allrep)); rval = [allrep[i] for i in perm[:20]]; replay = [allrep[i] for i in perm[20:]]
    meta = dict(args=vars(a), labels=os.path.relpath(LABELS, ROOT), trainable_params=int(sum(np.prod(w.shape) for w in tv)), total_params=int(mdl.count_params()),
                n_train_points=len(train), train_counts={k: sum(1 for t in train if t[3] == k) for k in "LNS"}, n_val_points=len(val),
                val_lake=int(sum(t[2] for t in val)), n_replay_train=len(replay), n_replay_val=len(rval))
    print(json.dumps(meta), flush=True); json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    opt = tf.keras.optimizers.Adam(a.lr); PT = np.zeros((480, 480), "float32"); PT[239:242, 239:242] = 1
    bce = lambda y, p: -(y * tf.math.log(p + 1e-7) + (1 - y) * tf.math.log(1 - p + 1e-7))

    @tf.function(reduce_retracing=True)
    def step(x, yp, mp, yd, wd, te, wt, yr, mr):
        with tf.GradientTape() as g:
            p = mdl(x, training=False)[..., 0]
            lp = tf.reduce_sum(bce(yp, p[0]) * mp) / 9.0
            ld = tf.reduce_sum(bce(yd, p[0]) * wd) / tf.maximum(tf.reduce_sum(tf.cast(wd > 0, tf.float32)), 1.0)
            lc = tf.reduce_sum(bce(te, p[0]) * wt) / tf.maximum(tf.reduce_sum(tf.cast(wt > 0, tf.float32)), 1.0)
            lr_ = tf.reduce_sum(bce(yr, p[1:]) * mr) / tf.maximum(tf.reduce_sum(mr), 1.0)
            lsp = tf.add_n([tf.reduce_sum(tf.square(w - v)) for w, v in zip(tv, w0)])
            loss = lp + a.dense_w * ld + lc + a.replay_w * lr_ + a.sp_w * lsp
        opt.apply_gradients(zip(g.gradient(loss, tv), tv))
        return loss, lp, ld, lc, lr_, lsp

    @tf.function(reduce_retracing=True)
    def fwd(x): return mdl(x, training=False)[..., 0]

    def val_eval():
        ps, ys = [], []
        for i in range(0, len(val), 2):
            b = val[i:i + 2]; x = np.stack([normalize(np.load(t[0])["feat"].astype("float32")) for t in b])
            if len(b) == 1: x = np.concatenate([x, x])
            ps += list(fwd(x).numpy()[:len(b), 240, 240]); ys += [t[2] for t in b]
        ps, ys = np.clip(np.array(ps), 1e-7, 1 - 1e-7), np.array(ys); pb = float(-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps))); pr = ps > 0.9
        tp, fp, fn = int((pr & (ys == 1)).sum()), int((pr & (ys == 0)).sum()), int((~pr & (ys == 1)).sum())
        rb, rtp, rfp, rfn, rn = 0.0, 0, 0, 0, 0
        for f in rval:
            z = np.load(f); x = normalize(z["feat"].astype("float32"))[None]; x = np.concatenate([x, x]); p = np.clip(fwd(x).numpy()[0], 1e-7, 1 - 1e-7)
            l = z["label"]; m = (l != 255) & np.isfinite(z["feat"][..., 0].astype("float32")); y = (l == 1)
            rb += float(-(y * np.log(p) + (1 - y) * np.log(1 - p))[m].sum()); rn += int(m.sum()); q = p > 0.9
            rtp += int((q & y & m).sum()); rfp += int((q & ~y & m).sum()); rfn += int((~q & y & m).sum())
        rb /= max(rn, 1)
        return dict(val_bce=round(pb, 5), val_f1_090=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn, replay_val_bce=round(rb, 5),
                    replay_val_f1_090=round(2 * rtp / max(2 * rtp + rfp + rfn, 1), 4), score=round(pb + rb, 5))

    hist = [dict(val_eval(), epoch=0)]; print(json.dumps(hist[0]), flush=True)
    best = 1e9; best_ep = 0; bad = 0; t_start = time.time()
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(len(train)); t0 = time.time(); ls = []
        for s, i in enumerate(order):
            f, d, y, lab, _ = train[i]; z = np.load(f); fx = z["feat"].astype("float32"); te = z["teacher"].astype("float32"); Mk = np.load(d)["mask"]
            yd = (Mk == 1).astype("float32"); wd = np.where(Mk == 255, 0, np.where(Mk == 2, a.slush_w, 1.0)).astype("float32")
            valid = np.isfinite(fx[..., 0]).astype("float32"); wt = valid * np.where(Mk == 255, a.close_w, a.close_lab_w).astype("float32")
            ymask = PT * (a.slush_w if lab == "S" else 1.0)
            fx, te, ymask, yd, wd, wt = aug(rng, fx, te, ymask, yd, wd, wt)
            rx, rl = [], []
            for _ in range(2):
                rz = np.load(replay[int(rng.integers(len(replay)))]); x_, l_ = aug(rng, rz["feat"].astype("float32"), rz["label"]); rx.append(x_); rl.append(l_)
            mr = np.stack([(l_ != 255) & np.isfinite(x_[..., 0]) for x_, l_ in zip(rx, rl)]).astype("float32")
            x = np.stack([normalize(fx)] + [normalize(x_) for x_ in rx])
            out = step(x, np.full((480, 480), y, "float32") * (ymask > 0), ymask, yd, wd, te, wt, np.stack([(l_ == 1).astype("float32") for l_ in rl]), mr)
            ls.append([float(v) for v in out])
            if s % 50 == 0: print(f"ep {ep} step {s}/{len(order)} loss {np.mean(ls, 0).round(4).tolist()} {time.time() - t0:.0f}s", flush=True)
        v = val_eval(); v.update(epoch=ep, train_loss=np.mean(ls, 0).round(5).tolist(), sec=round(time.time() - t0)); hist.append(v); print(json.dumps(v), flush=True)
        os.makedirs(os.path.join(a.out, "epochs"), exist_ok=True); np.savez(os.path.join(a.out, "epochs", f"ep{ep}.npz"), *[w.numpy() for w in tv])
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
    mdl.save_weights(os.path.join(a.out, "best.weights.h5"))
    json.dump(dict(meta, history=hist, selected_epoch=sel, guard_failed=guard_failed, epoch0=hist[0], total_sec=round(time.time() - t_start)), open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print("selected epoch", sel, "guard_failed", guard_failed, "(epoch 0 = released model:", hist[0], ")", flush=True)


if __name__ == "__main__": main()
