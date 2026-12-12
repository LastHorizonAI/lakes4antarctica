# Trusted test set v1 - rules (written 2026-11-28 21:05 PT, BEFORE any model was scored on it)

Goal: a test set of points whose lake / not-lake status does not depend on human labelling, on any DLR-released or fine-tuned model of ours
(except PolarLakes, see caveat), and on no model under test. Built only from the frozen **held-out blocks** of `labels/split_v1.json`
(349 held-out points, no overlap with any training / validation point or block). Everything is provisional; nothing is public.

## Sources (all free, no accounts)
| id | source | what it votes on | licence |
|---|---|---|---|
| PHYS | Moussavi et al. 2020 S2 threshold rule (NDWI_ice>0.18 & B3-B4>0.09, rock and cloud masks) applied to the point's own S2 L2A scene (`runs/2026-11-28_r2/bands/points`), 3x3 pixels around the point | water / not-water on the label date | method CC-BY-4.0 |
| MULTI | the same rule on every OTHER S2 scene of the same shelf and season within +-20 days that exists in our map archive (`maps/**/<date>.json`), 3x3 pixels | does the water persist / stay absent on other dates | method CC-BY-4.0, Copernicus S2 |
| PL | PolarLakes bi-weekly lake maps (Baumhoer et al. 2026, doi:10.15489/uiusp1di1i62, CC-BY-4.0), periods p-1, p, p+1 around the label date. **Only exists up to 2024, so it votes only for 2023/24 points.** Caveat: PolarLakes is DLR's own model family (S2 U-Net + S1), so on 2023/24 points it is NOT independent of the released DLR model; the 2023/24 slice therefore favours DLR, and results are also reported on the 2024/25 + 2025/26 slice (PL-free). | lake / not-lake on neighbouring dates | CC-BY-4.0 |
| S1 | Sentinel-1 GRD HH (Planetary Computer), nearest scene within +-3 days, local contrast (power in the 60 m disc minus power in the 300-600 m ring, dB; `scripts/r3_s1.py`). VETO only (see below). | veto | Copernicus open |
| (not used) | Moussavi 2020 Landsat-8 lake dataset (73.5 GB, captcha download, 2013-2020), Landsat 8/9 same-season scenes (not implemented in time), Dell 2024 (repository HTTP 503), PlanetScope (needs an account, not created) | - | - |

## Per-source vote at a point (3x3 pixel centre block, 9 pixels)
- PHYS / MULTI (per scene): WATER if all 9 pixels satisfy the rule; DRY if all 9 are finite, not cloud (B11<=0.1) and none satisfies the rule; otherwise MIXED. A scene with any NaN or cloud pixel in the block is INVALID and ignored.
  - PHYS must be WATER (for a lake) or DRY (for not-lake). MIXED / INVALID -> tricky.
  - MULTI: needs >=1 valid other scene. For a lake every valid other scene must be WATER; for not-lake every valid other scene must be DRY. Any MIXED, or a mix of WATER and DRY, -> tricky. No valid other scene -> tricky ("single date only").
- PL (2023/24 only): a period counts as LAKE if >=5 of the 9 pixels are lake. Lake needs >=2 of the periods that exist to be LAKE; not-lake needs 0 pixels of lake in every existing period (>=2 periods exist). Otherwise tricky.
- S1 veto (applied when an S1 scene exists; no scene = no veto): a lake is vetoed if contrast_db > +2.0 (clearly brighter than surroundings); a not-lake is vetoed if contrast_db < -4.0 (clearly darker). The thresholds were fixed from the tails of the train/val contrast distribution (`runs/2026-11-28_r3/s1_points.jsonl`: roughly the 90th / 5th percentile). NOTE: on train/val the S1 contrast did not separate lake from not-lake (AUC 0.55), so this veto is a weak, unvalidated source; it is reported separately so its effect can be seen.

## Decision
- TRUSTED LAKE   = PHYS WATER and MULTI all-WATER (>=1 valid other scene) and (2023/24: PL lake) and no S1 veto.
- TRUSTED NOT    = PHYS DRY   and MULTI all-DRY   (>=1 valid other scene) and (2023/24: PL not-lake) and no S1 veto.
- everything else = TRICKY (sources disagree, mixed, or too little evidence). Never scored. Listed in `tricky.csv` with the reason; the 'expert-check' list is up to 50 of them chosen by a fixed-seed (seed 20261128) draw, stratified by shelf, preferring points where one source says lake and another says not-lake.
- The AI labels of the held-out points are NOT used to build this set (only to report agreement afterwards).

## Honest limitations (written in advance)
1. PHYS and MULTI are one physics rule applied to different dates: independent observations, not independent rules. Any model that *is* that rule (Moussavi 2020 baseline, and to a lesser extent Corr 2022 / Stokes 2019 / NDWI_ice) is partly circular on this set; those rows are reported but cannot be used to claim anything.
2. By construction the set contains easy points (consistent, persistent, unambiguous). It measures agreement on clear cases, not accuracy on slush / shadow, which end up in 'tricky'. A model can look good here and still fail on tricky cases.
3. PL is DLR-family on 2023/24; S1 veto is unvalidated; no Landsat; no human check. The set is `trusted_v1` = "independent-rule consensus", not ground truth.
4. Paper-site masks are DLR's own hand-labelled expert masks and are already the primary test; no points were drawn there.

## Scoring (fixed in advance)
Centre-pixel F1 at p>0.9 for DLR released, round-1/2/3 seeds (seed means), seed ensembles, DLR+ours blends; baselines at their own rule; paired block bootstrap, 20,000 resamples, 95% CIs of (candidate - reference); also accuracy counts (tp/fp/fn/tn). Reported for all seasons and for the PL-free seasons (2024/25 + 2025/26) separately.
