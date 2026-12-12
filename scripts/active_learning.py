"""Active learning pack (round 2): rank train/val label points (never held-out, never already human-labelled) by how
much the independent detectors disagree, and render a spot-check-style sheet (lake / not lake / slush / skip).
Voters at the point: DLR released (A), mean of our 3 Step-3 seeds, physics (Moussavi core rule), Chudley 2026 U-Net.
score = disagreement (1-|2q-1|, q = share of the 4 voters saying lake) + closeness of A to 0.5 (1-|2p-1|)
        + 0.5 if labels v3 marked it slush + 0.3 on Roi Baudouin E (where slush over-prediction is suspected).
Top N with a minimum share of Baudouin-E. NOTHING IS SENT: files only, for the assistant/the owner to decide.
Usage: python scripts/active_learning.py --out runs/2026-11-28_r2/active_learning [--n 150]"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from l4a import ROOT  # noqa
R2 = os.path.join(ROOT, "runs", "2026-11-28_r2"); FT = os.path.join(ROOT, "runs", "2026-11-28_ft")


def rgb(B, half=80):
    c = B[240 - half:240 + half, 240 - half:240 + half][..., [2, 1, 0]].astype("float32")
    c = np.nan_to_num(c); lo, hi = np.percentile(c, 1), np.percentile(c, 99.5)
    return np.clip((c - lo) / max(hi - lo, 1e-3), 0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--min_baudouin_e", type=int, default=50); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels", "labelset_v3.csv")))
            if r["split"] in ("train", "val") and not r["spotcheck_id"] and r["v3_source"] != "no_crop"]
    cand = []
    for r in rows:
        pid = r["pid"]
        try:
            B = np.load(os.path.join(R2, "bands", "points", pid + ".npz"))["bands"].astype("float32")
            pA = float(np.load(os.path.join(FT, "cache", "points", pid + ".npz"))["teacher"][240, 240])
            S = np.load(os.path.join(R2, "labels_v3", "cropprobs", pid + ".npz")); pS = float(np.mean([S[k][240, 240] for k in ("s0", "s1", "s2")]))
            pC = float(np.load(os.path.join(R2, "baselines", "chudley_crops", pid + ".npz"))["prob"][240, 240])
        except FileNotFoundError:
            continue
        b2, b3, b4, b8, b11, b12 = B[240, 240]
        ndi = (b2 - b4) / (b2 + b4) if (b2 + b4) else np.nan; ndsi = (b3 - b11) / (b3 + b11) if (b3 + b11) else np.nan
        phys = bool(ndi > 0.18 and (b3 - b4) > 0.09 and not (ndsi > 0.85 and b2 < 0.4) and not b11 > 0.1)
        q = np.mean([pA > 0.5, pS > 0.5, phys, pC > 0.5])
        sc = (1 - abs(2 * q - 1)) + (1 - abs(2 * pA - 1)) + (0.5 if r["v3_label"] == "S" else 0) + (0.3 if r["aoi"] == "Baudouin-E" else 0)
        cand.append(dict(pid=pid, shelf=r["aoi"], date=r["date"], lon=r["lon"], lat=r["lat"], split=r["split"], ai_label=r["ai_label"],
                         v3_label=r["v3_label"], p_released=round(pA, 3), p_ours_mean=round(pS, 3), physics_water=int(phys),
                         p_chudley=round(pC, 3), ndwi_ice=round(float(ndi), 3), score=round(float(sc), 3)))
    cand.sort(key=lambda c: -c["score"])
    be = [c for c in cand if c["shelf"] == "Baudouin-E"][:a.min_baudouin_e]; rest = [c for c in cand if c not in be]
    pick = sorted(be + rest[:max(a.n - len(be), 0)], key=lambda c: -c["score"])[:a.n]
    for i, c in enumerate(pick): c["rank"] = i + 1; c["card"] = f"AL{i + 1:03d}"
    keys = ["rank", "card"] + [k for k in pick[0] if k not in ("rank", "card")]
    with open(os.path.join(a.out, "al_ranked.csv"), "w", newline="") as o:
        w = csv.DictWriter(o, fieldnames=keys); w.writeheader(); w.writerows(pick)
    with open(os.path.join(a.out, "al_answers_template.csv"), "w", newline="") as o:
        w = csv.writer(o); w.writerow(["card", "date", "lon", "lat", "answer (lake / not lake / slush / skip)", "sure? (yes/no)", "note"])
        for c in pick: w.writerow([c["card"], c["date"], c["lon"], c["lat"], "", "", ""])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for pg in range(0, len(pick), 25):
        fig, axs = plt.subplots(5, 5, figsize=(15, 15.6))
        for ax, c in zip(axs.ravel(), pick[pg:pg + 25] + [None] * 25):
            ax.axis("off")
            if c is None: continue
            B = np.load(os.path.join(R2, "bands", "points", c["pid"] + ".npz"))["bands"]
            ax.imshow(rgb(B)); ax.plot([80, 80], [62, 72], "r-", [80, 80], [88, 98], "r-", [62, 72], [80, 80], "r-", [88, 98], [80, 80], "r-", lw=1.2)
            ax.set_title(f"{c['card']}  {c['shelf']}  {c['date']}", fontsize=9)
        fig.suptitle("Is the pixel at the red cross: lake / not lake / slush / skip?  (1.6 km x 1.6 km, Sentinel-2 true colour)", fontsize=12)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"al_sheet_{pg // 25 + 1}.png"), dpi=80); plt.close(fig)
    st = dict(n=len(pick), n_candidates=len(cand), by_shelf={s: sum(c["shelf"] == s for c in pick) for s in ("Nivlisen", "Riiser", "Baudouin-W", "Baudouin-E")},
              v3_slush=sum(c["v3_label"] == "S" for c in pick), voters_split=int(sum(0 < np.mean([c["p_released"] > .5, c["p_ours_mean"] > .5, c["physics_water"], c["p_chudley"] > .5]) < 1 for c in pick)))
    json.dump(st, open(os.path.join(a.out, "al_stats.json"), "w"), indent=1)
    open(os.path.join(a.out, "README.md"), "w").write(
        "# Active-learning label pack (round 2) - NOT SENT\n\n150 most-uncertain train/val points (held-out never included), ranked in "
        "`al_ranked.csv` (scores/votes), sheets `al_sheet_*.png` (25 cards each, red cross = the pixel), answers go in "
        "`al_answers_template.csv`: lake / not lake / slush / skip, and sure? yes/no. Skip whenever unsure; confident answers are "
        "worth more than many hedged ones. Built by `scripts/active_learning.py`.\n\n" + json.dumps(st, indent=1) + "\n")
    print(json.dumps(st))


if __name__ == "__main__":
    main()
