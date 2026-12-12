# Metrics note: round 2, public-model leaderboard (2026-11-28, America/Vancouver)

All numbers from `runs/2026-11-28_r2/{compare.json, compare_all.json, final_table.json}`; independently recomputed by
`scripts/verify_compare_all.py` (-> `verify_compare_all.json`, 120 checks, RNG 777, 5000 resamples) and `verify_ft_compare.py`
(round 1). Every point estimate matched exactly. One CI flipped verdict (r2 vs Corr, paper sites; lower bound on 0), resolved with
20,000 resamples = "no detectable difference". `final_table.py` uses 20,000 resamples (compare_all.py 2,000).
All lake AREAS elsewhere in the repo remain PROVISIONAL. Nothing was sent or posted.

## Test sets and how to read them
- **paper16**: DLR's 16 paper test sites, pooled-pixel F1 at p>0.9 with sieve + coastline mask; site bootstrap. Public baselines are
  scored on **13 sites** (Enderby x3 missing: the local Sen2Cor image is gone), so every baseline pair uses those 13 sites (DLR 0.9018 on them);
  DLR-vs-ours pairs use all 16.
- **held-out blocks**: 243 points / 62 frozen blocks (split_v1 sha 4e74245b...), centre-pixel F1 vs **AI labels** (not human-checked);
  block bootstrap. Baselines are scored by their own rule (binary), DLR/ours at p>0.9. Held-out points were sampled around DLR-model-lake
  and hard strata, so this is a stratified sanity set, not area accuracy.
- Win rule (pre-set): 95% paired CI of (ours - model) > 0 on paper sites AND held-out blocks, against DLR and every public model.

## Leaderboard (F1)
| Model | paper16 (16 sites) | paper13 (13 sites) | LarsenC-2-1 | held-out (243) | human strict | human lenient |
|---|---|---|---|---|---|---|
| DLR released (A) | **0.8811** | **0.9018** | 0.524 | 0.9412 | 14/15 | 20/24 |
| Moussavi 2020 rule | n/a | 0.8501 | 0.574 | 0.975 | 14/15 | 22/24 |
| Corr 2022 Dual-NDWI | n/a | 0.8213 | 0.556 | 0.9816 | 14/15 | 22/24 |
| Stokes 2019 NDWI>0.30 | n/a | 0.7789 | 0.498 | 0.9639 | 14/15 | 21/24 |
| NDWI_ice>0.25 | n/a | 0.6996 | 0.768 | 0.8844 | 13/15 | 18/24 |
| Chudley 2026 U-Net (Greenland, p>0.5) | n/a | 0.727 | 0.761 | 0.831 | 13/15 | 17/24 |
| Ours round 1 (3-seed mean) | 0.8571 | 0.8780 | 0.598-0.653 | 0.9511 | 14/15 | 20-21/24 |
| Ours round 2 (3-seed mean) | 0.8492 | 0.8717 | 0.612-0.675 | 0.9281 | 14/15 | 20/24 |
| Ensemble round 1 seeds | 0.8587 | 0.8797 | 0.633 | 0.9487 | 14/15 | 20/24 |
| Ensemble round 2 seeds | 0.8503 | 0.873 | 0.652 | 0.9281 | 14/15 | 20/24 |
| Ensemble all 6 seeds | 0.8548 | 0.8766 | 0.642 | 0.9281 | 14/15 | 20/24 |

Seeds (paper16): r1 0.8597 / 0.8650 / 0.8465; r2 0.8527 / 0.8531 / 0.8418.

## Paired differences, 95% CI (candidate minus model)
| Candidate | vs DLR paper16 | vs DLR held-out | vs Moussavi p13 / held | vs Corr p13 / held | vs Stokes p13 / held | vs NDWI_ice p13 / held | vs Chudley p13 / held |
|---|---|---|---|---|---|---|---|
| Round 1 | -0.024 [-0.064, -0.002] worse | +0.010 [-0.037, 0.069] n.s. | +0.028 [0.004, 0.091] better / [-0.063, 0.012] n.s. | +0.057 [0.008, 0.129] better / [-0.069, -0.003] worse | +0.099 [0.011, 0.284] better / n.s. | +0.178 better / +0.067 [0.029, 0.122] better | +0.151 better / +0.120 better |
| Round 2 | -0.032 [-0.075, -0.008] worse | -0.013 [-0.086, 0.055] n.s. | +0.022 [-0.004, 0.087] n.s. / [-0.094, -0.017] worse | +0.050 [0.000, 0.125] n.s. / [-0.116, -0.013] worse | +0.093 [0.003, 0.279] better / n.s. | +0.172 better / +0.044 [0.000, 0.097] n.s. | +0.145 better / +0.097 better |
| Ensemble r1 | -0.022 [-0.063, 0.001] n.s. | +0.007 [-0.043, 0.069] n.s. | better / n.s. | better / worse | better / n.s. | better / better | better / better |
| Ensemble all6 | -0.026 [-0.069, -0.002] worse | -0.013 n.s. | better / worse | better / worse | better / n.s. | better / n.s. | better / better |

DLR vs public (DLR minus model, paper13 / held-out): Moussavi +0.052 [0.027, 0.158] better / -0.034 n.s.; Corr +0.081 [0.043, 0.159] better /
-0.040 n.s.; Stokes +0.123 better / n.s.; NDWI_ice +0.202 better / +0.057 n.s.; Chudley +0.175 better / +0.110 [0.026, 0.216] better.

Round 2 vs round 1 (3-seed means, 20,000 resamples): paper16 -0.0079 [-0.0152, -0.0030] (round 2 worse); held-out -0.023 [-0.060, -0.001] (worse).

## Gate verdict
- **Non-inferiority gate (reject any seed below DLR on paper16 = 0.8811): all 6 seeds rejected** (r1 0.8597/0.8650/0.8465; r2 0.8527/0.8531/0.8418).
  No ensemble passes either (best: r1 ensemble 0.8587, CI vs DLR [-0.063, +0.001], i.e. a statistical tie at best, still lower).
- **Win claim: NO.** No candidate is significantly better than DLR on either test, nor than every public model. **DLR's released model is
  still the best public model on the paper sites**, significantly ahead of all five other public methods there.
- What we can say honestly: round 1/round 2 beat the weakest public methods (NDWI_ice, Chudley, Stokes) on paper sites; fine-tuning helps
  the hard LarsenC sites (LarsenC-2-1 0.52 -> 0.60-0.68; LarsenC-1-2 0.25 -> 0.48-0.54) but loses 0.03-0.15 F1 on Nivlisen-1-2,
  GeorgeVI, Enderby, Roi-1-1, i.e. the pattern of copying our AI labels' habits.

## Uncertainties and caveats
- **Held-out labels are AI labels** (blind visual, not human-checked); simple rules score *higher* than DLR there (Corr 0.98 vs 0.94, n.s.),
  which says the AI labels favour "obvious" water, not that rules are better. Human confident labels: n=15, can't separate any model.
- **Round-2 held-out F1 is identical (0.9281) for all 3 seeds** (tp71 fp0 fn11 tn161, 17 decisions changed vs DLR each). The seeds' point
  probabilities do differ (30 of 886 points flip between seeds 0 and 1), so this is not a copy bug; the three seeds suppress the same
  borderline points. Held-out has only 82 lake points, 62 blocks. Round 2 removes DLR's 8 held-out false positives but loses 9 more lake points (fn 2 -> 11).
- Roi Baudouin E held-out (n=24, 4 lakes): DLR tp4 fp1; our seeds tp1 fp0 fn3 -> the fine-tuned models under-detect there (slush suppression
  overshoots or labels disagree). Riiser held-out (4 lakes): DLR 4 tp / 4 fp; ours 1-2 tp / 0 fp. Tiny n, not significant.
- Baselines are applied unchanged to L2A BOA (defined on L1C TOA), no B10 cirrus; Chudley is Greenland-trained and out-of-domain; none was tuned.
- Enderby x3 missing for baselines; DLR vs baselines is on 13 sites.
- compare_all.py (2,000 resamples) had one borderline flip (see top); use `final_table.json` (20,000) for any quoted CI.
- Labels v3 are AI/consensus labels, not human-checked; 116 of 335 train points have no consensus and were left out; 7 slush points only.
- Inherited audit notes (the internal reviewer, on 80c591c): pytest there was 63 passed/9 skipped (committed log said 60); Nivlisen 2025/26 union 206.4497 km2
  (lower bound; supersedes 165.48); Roi Baudouin E 534.50/485.12 km2 likely slush, do not quote (exceeds every PolarLakes Baudouin bi-weekly max 293.91 km2);
  Riiser 2023/24 IoU with PolarLakes 0.0 -> Riiser is a hard/false-positive shelf; the spot-check CSV had ai_label pre-filled (not fully blind) and
  16/50 points are in train/val blocks, so it is not a held-out accuracy number; a threshold sweep on AI labels slightly prefers 0.95 over 0.9
  (0.9 stays pre-registered). Current tests: 76 passed, 9 skipped.

## Round-3 plan (NOT started; needs no money)
Round 2 failed the gate, so the lever is not more of the same fine-tune but better supervision and a different training target:
1. **Human-checked labels where it matters.** The 150-card active-learning pack (`runs/2026-11-28_r2/active_learning/`: 50 Roi Baudouin E, 40 Nivlisen,
   34 Riiser, 26 Roi Baudouin W; lake / not lake / slush / skip, "sure?") is ready; confident answers only. Not sent.
2. **Open labels with attribution** (all CC-BY, see `labels/SOURCES.md`): the DLR train tiles already in replay; PolarLakes bi-weekly products for
   Nivlisen/Riiser/Baudouin 2022-2024 as weak masks (CC-BY-4.0, DOI 10.15489/uiusp1di1i62), only where >=2 dates agree and our physics rule agrees; Dell 2024
   slush/ponded-water maps (CC-BY-4.0, DOI 10.17863/CAM.108421) as a slush prior; Moussavi 2020 Landsat lakes (CC-BY-4.0) for Roi Baudouin/Nivlisen/Riiser.
   **Dirscherl 2021 (DLR geoservice) has no stated licence: do not use without DLR's OK.**
3. **Sentinel-1 slush check** (Planetary Computer anonymous SAS works; S1 backscatter separates slush from open water): build a per-point S1 flag on Roi Baudouin E, use it as a label filter, not a model input.
4. **Do not train against AI labels at DLR-test-like sites.** Train only the last decoder layers (or a small adapter/LoRA-style bias per site type) with a
   KL-to-DLR penalty strong enough that paper16 F1 cannot drop; pre-declare the gate again (every seed >= 0.8811 on paper16) and evaluate on human labels for the held-out blocks.
5. **Seed ensemble**: already evaluated (this note): does not rescue the gate (round-1 ensemble 0.8587 vs 0.8811, CI [-0.063, +0.001]).
6. A GPU is still not needed; the bottleneck is labels (see `notes/gpu-estimate-2026-11-28.md`).
