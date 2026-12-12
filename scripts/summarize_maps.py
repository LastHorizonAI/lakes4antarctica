"""Write maps/SUMMARY.md + maps/<season>/MANIFEST.json from the per-date JSON records (Nivlisen) and the per-shelf
records maps/<Riiser|Baudouin-W|Baudouin-E>/<season>/ (Step 3 shelves). ALL AREAS PROVISIONAL (no human spot check yet)."""
import glob, hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from l4a import ROOT  # noqa
M = os.path.join(ROOT, "maps")
lines = ["# Supraglacial lake maps (DLR released S2 U-Net, p > 0.9, coastline mask) - ALL AREAS PROVISIONAL", "",
         "**PROVISIONAL**: no human spot check has passed yet (labels so far are AI-only). Do not quote or publish areas. "
         "Season 'union' = maximum extent over the few processed dates (2-4 per season), NOT a full-season maximum: "
         "a lower bound on the true seasonal maximum extent where dates miss the peak or do not cover the whole AOI.", "",
         "## Nivlisen", "",
         "AOI: DLR PolarLakes `AOI_Nivlisen.shp` (2,643.6 km2). Grid: PolarLakes 10 m EPSG:3031 grid. "
         "Areas count only pixels with valid Sentinel-2 data inside the AOI. SCL cloud = ESA scene classes 8/9/10 "
         "(unreliable over snow; indicative only). 'Union' = maximum extent over the processed dates only.", "",
         "| Season | Date | S2 items (MGRS tiles) | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |",
         "|---|---|---|---|---|---|---|"]
for s in sorted(d for d in os.listdir(M) if os.path.isdir(os.path.join(M, d)) and d.startswith("20")):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(M, s, "20??-??-??.json")))]
    for r in recs:
        lines.append(f"| {s} | {r['date']} | {', '.join(t['item'] for t in r['tiles'])} | {100*r['valid_frac_of_aoi']:.1f}% | "
                     f"{100*r['scl_cloud_frac_of_valid']:.1f}% | {r['lake_km2']:.2f} | {r['lake_km2_in_scl_cloud']:.2f} |")
    sf = os.path.join(M, s, "season.json")
    if os.path.exists(sf):
        ss = json.load(open(sf))
        lines.append(f"| **{s}** | union of {len(ss['dates'])} dates | | {100*ss['union_valid_frac_of_aoi']:.1f}% | | "
                     f"**{ss['union_max_extent_lake_km2']:.2f}** (max single date {ss['max_single_date_lake_km2']:.2f} on {ss['max_single_date']}) | |")
    man = {}
    for f in sorted(glob.glob(os.path.join(M, s, "*"))):
        if f.endswith("MANIFEST.json"):
            continue
        man[os.path.basename(f)] = dict(bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest())
    json.dump(man, open(os.path.join(M, s, "MANIFEST.json"), "w"), indent=1)
pc = os.path.join(M, "2023-24", "polarlakes_comparison.json")
if os.path.exists(pc):
    lines += ["", "## 2023/24 overlap check against DLR PolarLakes bi-weekly maximum extent (S1+S2)", "",
              "| Our date | PolarLakes period file | Ours km2 | PolarLakes km2 (raster, in our valid area) | PolarLakes stats.csv max_area_km2 | IoU | Ours inside PL | PL inside ours |",
              "|---|---|---|---|---|---|---|---|"]
    for d, r in json.load(open(pc)).items():
        lines.append(f"| {d} | {r['polarlakes_file']} | {r['ours_km2']:.2f} | {r['polarlakes_km2_in_our_valid']:.2f} | "
                     f"{r['polarlakes_stats_csv_max_area_km2']} | {r['iou']} | {r['frac_of_ours_in_polarlakes']} | {r['frac_of_polarlakes_in_ours']} |")
SH = {"Riiser": "Riiser-Larsen", "Baudouin-W": "Roi Baudouin W (clip of DLR AOI)", "Baudouin-E": "Roi Baudouin E (clip of DLR AOI)"}
lines += ["", "**Nivlisen 2025-26 is a LOWER BOUND** (206.45 km2, 6 dates): no single date gives full clear-sky coverage near the peak - "
          "2025-12-28, 2026-01-07 and 2026-01-17 cover only ~78-79% of the AOI, and 2026-01-31 / 2026-02-20 are full coverage but "
          "thin-cloud/haze affected (SCL cloud 67% / 58% of covered area; SCL over-flags snow, quicklook shows haze over the lake "
          "chains, 85 of the 124 km2 of 2026-01-31 lake pixels lie under SCL cloud). Other late Jan/Feb 2026 Nivlisen scenes were "
          ">90% SCL-cloud and not used.", "", "## Step 3 shelves (2 low-cloud dates per season; PROVISIONAL)", ""]
for sh, nm in SH.items():
    lines += [f"### {nm}", "", "| Season | Date | S2 tiles | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |", "|---|---|---|---|---|---|---|"]
    for s in sorted(glob.glob(os.path.join(M, sh, "20??-??"))):
        sn = os.path.basename(s)
        for f in sorted(glob.glob(os.path.join(s, "20??-??-??.json"))):
            r = json.load(open(f))
            lines.append(f"| {sn} | {r['date']} | {len(r['tiles'])} | {100*r['valid_frac_of_aoi']:.1f}% | {100*r['scl_cloud_frac_of_valid']:.1f}% | {r['lake_km2']:.2f} | {r['lake_km2_in_scl_cloud']:.2f} |")
        sf = os.path.join(s, "season.json")
        if os.path.exists(sf):
            ss = json.load(open(sf))
            lines.append(f"| **{sn}** | union of {len(ss['dates'])} dates | | {100*ss['union_valid_frac_of_aoi']:.1f}% | | **{ss['union_max_extent_lake_km2']:.2f}** (max single date {ss['max_single_date_lake_km2']:.2f} on {ss['max_single_date']}) | |")
    lines.append("")
open(os.path.join(M, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
