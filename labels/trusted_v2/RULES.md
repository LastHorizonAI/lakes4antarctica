# Trusted test set v2 - rules (written 2026-11-29 ~00:10 PT, BEFORE any model was scored on v2)

v2 = v1 (110 trusted points, `labels/trusted_v1`, rules unchanged except the melt gate below) + NEW candidate points drawn inside the **frozen held-out blocks** of
`labels/split_v1.json` (script `scripts/trusted_v2_gen.py`, seed 20261129, seasons 2018/19-2023/24, 4 AOIs). Why: v1 was too small (19 lakes, 0 Riiser / Baudouin points) and
saturated (physics-rule baselines score 1.0 because the labels ARE that rule). v2 is larger and has more independent sources, but is still NOT ground truth.
Everything is provisional; nothing is public. No model prediction (DLR, our seeds, public models) enters any label.

## Leak guard
New candidate centres must lie in a held-out block and outside the +-2.7 km footprint of every train/val point crop of `labels/labelset_v4.csv`; the round-4 pilot
crops never touch held-out blocks (`pilot_crops_v5.py` guard). v1 points keep the v1 guard (centre in a held-out block; a few training crops may overlap their surroundings - known caveat).

## Sources and votes (all free, no accounts)
| id | source | vote |
|---|---|---|
| PHYS | Moussavi 2020 S2 rule (NDWI_ice>0.18 & B3-B4>0.09; rock mask; cloud B11>0.1) on the point's own S2 L2A scene, 3x3 px | WATER (all 9 px) / DRY (no px, all valid) / MIXED / INVALID |
| MULTI | same rule on up to 3 OTHER S2 scenes (cloud<50 %) of the same shelf within +-20 days | list of WATER/DRY/MIXED/INVALID/NO_TILE |
| PL | PolarLakes bi-weekly masks, periods p-1,p,p+1 (CC-BY-4.0). **DLR model family -> not independent of DLR released** | per period: #lake px of 3x3 |
| TUCK | Tuckett et al. 2025 annual max meltwater extent (Landsat-8, 30 m, CC-BY-4.0), same season; **only seasons <= 2020/21** | lake: any meltwater within +-30 m; not-lake: none within +-60 m |
| MELT | Picard 2025 passive-microwave melt flags (25 km), 60 days to the S2 date | **recorded only, no veto** (see amendment) |
| LS | Landsat-8/9 Collection-2 L2 SR (Planetary Computer, anonymous), scene within +-3 days, cloud<60 %, centre 30 m pixel, rule: (B2-B4)/(B2+B4)>0.18 & B3-B4>0.09, B6>0.1 -> INVALID | WATER/DRY/INVALID/NONE |
| S1 | v1 points only: Sentinel-1 veto exactly as in v1 (weak, unvalidated; not collected for new points) | veto |

## Decision (per candidate)
- Valid MULTI votes = WATER/DRY/MIXED only. PL "valid periods" = those with all 9 px inside the PolarLakes domain.
- **TRUSTED LAKE** = PHYS WATER and >=1 valid MULTI vote and all valid MULTI = WATER and PL (>=2 valid periods, >=2 of them with >=5 lake px) and (TUCK applicable -> TUCK lake) and (LS in WATER/DRY -> WATER) and no S1 veto (v1).
- **TRUSTED NOT** = PHYS DRY and >=1 valid MULTI vote and all valid MULTI = DRY and PL (>=2 valid periods, all with 0 lake px) and (TUCK applicable -> no meltwater) and (LS in WATER/DRY -> DRY) and no S1 veto (v1).
- Anything else = **TRICKY** (never scored; listed in `tricky.csv`; the 'expert-check' list is a fixed-seed draw of up to 50 tricky points where two sources disagree).
- **PL-free variant `label_noPL`**: the same rules without the PL vote (PHYS+MULTI+TUCK+MELT+LS [+S1 for v1]). Because PL is DLR-family, **the headline slice for model-vs-DLR comparisons is the PL-free variant**; the full variant is reported too.
- AI / human labels of v1 points are not used.

## Slices reported (fixed in advance)
all (full labels); PL-free labels; by shelf (counts, CIs only if >=3 blocks); seasons <=2020/21 (Tuckett applies) vs later. Metric: centre-pixel F1 at p>0.9 (baselines: own rule), tp/fp/fn/tn, paired block bootstrap 20,000, 95% CI of candidate - reference (Bonferroni CI for extra arms).

## Honest limitations (in advance)
1. PHYS/MULTI/LS are one physics-rule family on different dates/sensors: independent observations, not independent rules. Physics baselines (Moussavi, Corr, Stokes, NDWI) are partly circular; cannot support a claim.
2. Only easy/consistent points become trusted; slush and shadow cases land in tricky. A high score here does not prove slush skill.
3. Tuckett applies to <=2020/21 only; LS exists for a subset (cloud, overpass); PL is DLR-family; S1 veto is weak and v1-only.
4. No human check. Expert check of `tricky` is future work.

## AMENDMENT (2026-11-29 00:25 PT, before any model was scored on v2)
The MELT veto as first written (lake vetoed when the valid record shows 0 melt days in 60 days) removed 5 of the 19 v1 lakes, all confirmed by PHYS + MULTI + PolarLakes: the 25 km passive-microwave flags
miss small shelf melt. A veto that deletes visually/optically consistent lakes is worse than none, so MELT is now recorded (`melt_days60` column) but does not decide. The pilot-label MELT gate
(`pilot_crops_v5.py`) is a different thing (it makes a lake pixel 'ignore', never 'not-lake') and stays; its measured effect is reported with the pilot.
