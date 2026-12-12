"""Regenerate the headline results table and figure of the README from the saved run files (seconds; no data download).

    python scripts/make_release_figures.py            # writes results/headline_results.md and figures/paper16_delta_vs_dlr.png
    python scripts/make_release_figures.py --check    # exit 1 if the committed outputs differ from what the run files give

Inputs are the committed metrics only:
  runs/2026-12-09_DLR_released/summary.json        DLR released model (reference)
  runs/2026-12-09_DLR_tta4/summary.json            DLR + 4-way flip test-time augmentation
  runs/2026-12-10_TerraMind_tiny_head/summary.json TerraMind-1.0-tiny frozen encoder + light head, 3 seeds
  runs/2026-11-28_r3/compare_r3.json               our round-3 fine-tune (3 seeds), scored before the shared harness existed
  runs/2026-11-29_r4/compare_r4.json               our round-4 pilot fine-tune (2 seeds), same
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def collect():
    dlr = load("runs/2026-12-09_DLR_released/summary.json")
    tta = load("runs/2026-12-09_DLR_tta4/summary.json")
    tm = load("runs/2026-12-10_TerraMind_tiny_head/summary.json")
    r3 = load("runs/2026-11-28_r3/compare_r3.json")["candidates"]["r3"]["vs"]["DLR_released"]["paper"]
    r4 = load("runs/2026-11-29_r4/compare_r4.json")["candidates"]["pilot"]["vs"]["DLR_released"]["paper"]
    rows = []
    d16 = dlr["sets"]["paper16"]
    rows.append(dict(arm="DLR released (reference)", f1=d16["f1"], iou=d16["iou"], diff=None, ci95=None, ci99=None,
                     note="reproduced; paper reports 0.913 (see README)"))

    def harness_row(arm, summ, note):
        v = summ["vs"]["DLR_released"]["paper16"]
        return dict(arm=arm, f1=summ["sets"]["paper16"]["f1"], iou=summ["sets"]["paper16"]["iou"], diff=v["diff"],
                    ci95=v["ci"]["95"], ci99=v["ci"]["99.17"], note=note, each=v["cand_f1_each"])

    rows.append(harness_row("DLR + 4-way flip TTA", tta, "non-inferior, not a significant win"))
    rows.append(dict(arm="Our fine-tune r3 (mean of 3 seeds)", f1=r3["cand_f1"], iou=None, diff=r3["diff"], ci95=r3["ci"]["95"],
                     ci99=r3["ci"]["99.17"], note="no detectable difference; point estimate lower", each=r3["cand_f1_each"]))
    rows.append(dict(arm="Our fine-tune r4 pilot (mean of 2 seeds)", f1=r4["cand_f1"], iou=None, diff=r4["diff"], ci95=r4["ci"]["95"],
                     ci99=r4["ci"]["99.17"], note="no detectable difference; point estimate lower", each=r4["cand_f1_each"]))
    rows.append(harness_row("TerraMind-1.0-tiny, frozen encoder + head (mean of 3 seeds)", tm, "gate FAIL: every seed below DLR"))
    others = {}
    for name, summ in (("DLR released", dlr), ("DLR + 4-way flip TTA", tta), ("TerraMind-tiny head (mean of 3 seeds)", tm)):
        others[name] = {s: summ["sets"][s]["f1"] for s in ("heldout", "unseen", "trusted")}
    return rows, others


def fmt(x, signed=False):
    return ("%+.4f" % x) if signed else ("%.4f" % x)


def table(rows, others):
    out = ["| Arm (paper16, 16 sites) | F1 | IoU | F1 minus DLR | 95% CI of difference | Bonferroni 99.17% CI | Reading |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            r["arm"], fmt(r["f1"]), fmt(r["iou"]) if r["iou"] is not None else "n/a",
            fmt(r["diff"], True) if r["diff"] is not None else "n/a",
            "[%s, %s]" % (fmt(r["ci95"][0], True), fmt(r["ci95"][1], True)) if r["ci95"] else "n/a",
            "[%s, %s]" % (fmt(r["ci99"][0], True), fmt(r["ci99"][1], True)) if r["ci99"] else "n/a", r["note"]))
    out += ["", "| Other sets, F1 (p > 0.9) | held-out (204 pts, AI labels) | unseen Riiser-Larsen (148 pts, 24 lake, AI labels) | trusted-v2 (113 of 227 pts) |", "|---|---|---|---|"]
    for k, v in others.items():
        out.append("| %s | %s | %s | %s |" % (k, fmt(v["heldout"]), fmt(v["unseen"]), fmt(v["trusted"])))
    return "\n".join(out) + "\n"


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cand = [r for r in rows if r["diff"] is not None]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, r in enumerate(cand):
        y = len(cand) - 1 - i
        lo, hi = r["ci95"]
        colour = "#1b7837" if lo > 0 else ("#b2182b" if hi < 0 else "#555555")
        ax.plot([lo, hi], [y, y], color=colour, lw=2)
        ax.plot([r["diff"]], [y], "o", color=colour)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(cand)))
    ax.set_yticklabels([r["arm"].replace(", frozen encoder + head", "\n frozen encoder + head") for r in cand][::-1], fontsize=8)
    ax.set_xlabel("paper16 pooled F1 minus DLR released (p > 0.9, ocean mask)\nbars: paired site-bootstrap 95% CI; green = CI above 0, red = CI below 0", fontsize=8)
    ax.set_title("Difference to DLR released on DLR's 16 test sites (TTA: Bonferroni 99.17% CI includes 0)", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


def main():
    rows, others = collect()
    md = table(rows, others)
    md_path = os.path.join(ROOT, "results", "headline_results.md")
    fig_path = os.path.join(ROOT, "figures", "paper16_delta_vs_dlr.png")
    if "--check" in sys.argv:
        ok = os.path.exists(md_path) and open(md_path).read() == md
        print("headline_results.md", "matches" if ok else "DIFFERS")
        sys.exit(0 if ok else 1)
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    with open(md_path, "w") as f:
        f.write(md)
    figure(rows, fig_path)
    print("wrote", md_path, "and", fig_path)


if __name__ == "__main__":
    main()
