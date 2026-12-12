"""Blind labelling sheets (no prediction, probability or stratum shown): for each point an RGB chip (fixed stretch
0.3-1.05 reflectance, gamma 1.5, 640 m wide) and NDWI_ice = (B02-B04)/(B02+B04) (0..0.5), centre pixel boxed in red.
Usage: labelset_sheets.py <points.csv> <chips.npz> <outdir> [--per 20]"""
import argparse, csv, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--per", type=int, default=25); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
pts = sorted(csv.DictReader(open(a.csv)), key=lambda r: r["pid"]); Z = np.load(a.npz)
pts = [p for p in pts if p["pid"] in Z.files]; C = 32
for s in range(0, len(pts), a.per):
    fig, ax = plt.subplots(5, 10, figsize=(20, 11))
    for A in ax.flat: A.axis("off")
    for k, p in enumerate(pts[s:s + a.per]):
        x = Z[p["pid"]].astype("float32"); h = x.shape[1] // 2; x = x[:, h - C:h + C, h - C:h + C]
        rgb = np.clip((np.moveaxis(np.nan_to_num(x), 0, -1) - 0.3) / 0.75, 0, 1) ** 1.5
        with np.errstate(all="ignore"): nd = (x[2] - x[0]) / (x[2] + x[0])
        r, c = divmod(k, 5); A1, A2 = ax[r, 2 * c], ax[r, 2 * c + 1]
        A1.imshow(rgb, interpolation="nearest"); A2.imshow(np.nan_to_num(nd), vmin=0, vmax=0.5, cmap="Blues", interpolation="nearest")
        for A in (A1, A2): A.add_patch(Rectangle((C - 1.5, C - 1.5), 2, 2, fill=False, ec="red", lw=1.2))
        A1.set_title(p["pid"], fontsize=11); A2.set_title(f"NDWIice c={np.nan_to_num(nd[C, C]):.2f}", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, f"sheet_{s // a.per:02d}.png"), dpi=62); plt.close(fig)
print("sheets", (len(pts) + a.per - 1) // a.per)
