"""Part 2: train ONLY the light head on a frozen TerraMind-1.0-tiny encoder (see src/l4a/terramind_arm.py). CPU, $0.
Data (pre-declared, Dec 9 2026; never paper16 test sites, never held-out blocks, never the unseen shelf Riiser):
  replay : data/cache/tm_replay/*.npz (DLR TRAINING tiles, Riiser/Nivlisen/Roi excluded, no test-footprint overlap);
           each 480 crop -> 4 sub-patches of 224 (offsets 0/256), full pixel labels (255 ignored).
  points : labelset_v4 Nivlisen points, split=='train', v4_label L (lake) / N,S (not lake), loss on the centre pixel only.
  val    : labelset_v4 Nivlisen split=='val' points + every 10th replay crop (by sorted name) held out of training.
Loss: mean pixel BCE on replay + mean centre-pixel BCE on points. Adam 1e-3, batch 16, 20 epochs (run setting), best epoch by val loss.
Encoder tokens are computed once and cached (frozen encoder), so each seed only trains the head.
Usage: python scripts/tm_train.py --out runs/2026-12-09_TerraMind_tiny_head --seeds 0,1,2"""
import argparse, csv, glob, json, os, sys, time, resource
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT  # noqa
from l4a import terramind_arm as T  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=40); a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); enc = T.encoder()
X, Y, M, SPL, SRC = [], [], [], [], []      # normalised bands (224,224,6) f16, label (224,224) u8, 'pix'/'pt', split
rep = sorted(glob.glob(os.path.join(ROOT, "data/cache/tm_replay/*.npz")))
for i, f in enumerate(rep):
    z = np.load(f); b = T.norm_bands(z["bands"]); l = z["label"]
    for r0 in (0, 256):
        for c0 in (0, 256):
            lab = l[r0:r0 + 224, c0:c0 + 224]
            if (lab != 255).mean() < 0.5: continue
            X.append(b[r0:r0 + 224, c0:c0 + 224].astype("float16")); Y.append(lab); M.append("pix"); SPL.append("val" if i % 10 == 9 else "train"); SRC.append(os.path.basename(f))
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels/labelset_v4.csv"))) if r["aoi"] == "Nivlisen" and r["split"] in ("train", "val") and r["v4_label"] in ("L", "N", "S")]
npt = 0
for r in rows:
    f = os.path.join(ROOT, "data/cache/points", r["pid"] + ".npz")
    if not os.path.exists(f): continue
    b = T.norm_bands(np.load(f)["bands"][128:352, 128:352]); lab = np.full((224, 224), 255, "uint8"); lab[112, 112] = 1 if r["v4_label"] == "L" else 0
    X.append(b.astype("float16")); Y.append(lab); M.append("pt"); SPL.append(r["split"]); SRC.append(r["pid"]); npt += 1
X = np.stack(X); Y = np.stack(Y); M = np.array(M); SPL = np.array(SPL)
TOK = []
for i in range(0, len(X), 16):
    TOK.append(T.tokens(enc, torch.from_numpy(X[i:i + 16].astype("float32").transpose(0, 3, 1, 2))).numpy().astype("float16"))
TOK = np.concatenate(TOK); del enc
info = dict(n_patches=len(X), n_replay_patches=int((M == "pix").sum()), n_replay_crops=len(rep), n_points=npt,
            n_points_lake=int(sum(Y[i, 112, 112] == 1 for i in range(len(Y)) if M[i] == "pt")),
            split_counts={s: int((SPL == s).sum()) for s in ("train", "val")}, token_sec=round(time.time() - t0, 1))
print(json.dumps(info), flush=True)


def loss_on(head, idx):
    x = torch.from_numpy(X[idx].astype("float32").transpose(0, 3, 1, 2)); tk = torch.from_numpy(TOK[idx].astype("float32"))
    y = torch.from_numpy(Y[idx].astype("int64")); lg = head(tk, x); ok = y != 255
    pix = torch.from_numpy(M[idx] == "pix")[:, None, None] & ok; pt = torch.from_numpy(M[idx] == "pt")[:, None, None] & ok
    l = 0.
    if pix.any(): l = l + F.binary_cross_entropy_with_logits(lg[pix], y[pix].float())
    if pt.any(): l = l + F.binary_cross_entropy_with_logits(lg[pt], y[pt].float())
    return l


tr = np.where(SPL == "train")[0]; va = np.where(SPL == "val")[0]; res = dict(info=info, seeds={})
for s in [int(k) for k in a.seeds.split(",")]:
    torch.manual_seed(s); rng = np.random.default_rng(s); head = T.Head(); opt = torch.optim.Adam(head.parameters(), 1e-3)
    best = (1e9, -1); hist = []; ts = time.time()
    for ep in range(a.epochs):
        head.train(); p = rng.permutation(tr)
        for i in range(0, len(p), 16):
            opt.zero_grad(); l = loss_on(head, p[i:i + 16]); l.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(np.mean([float(loss_on(head, va[i:i + 32])) for i in range(0, len(va), 32)]))
        hist.append(round(vl, 4))
        if vl < best[0]:
            best = (vl, ep); torch.save(head.state_dict(), os.path.join(a.out, f"head_seed{s}.pt"))
    res["seeds"][s] = dict(best_epoch=best[1], best_val_loss=round(best[0], 4), val_loss=hist, sec=round(time.time() - ts, 1))
    print(json.dumps({"seed": s, **res["seeds"][s]}), flush=True)
res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
json.dump(res, open(os.path.join(a.out, "train.json"), "w"), indent=1)
