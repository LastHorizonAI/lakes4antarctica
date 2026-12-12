# Round 4 (CPU data pilot) metrics - 2026-11-29

Written 06:10 PT by Last Horizon. All numbers are from runs/2026-11-29_r4/compare_r4.json (20,000 paired bootstrap resamples) and trusted_v2_scores.json. Paper16 F1 per arm was recomputed independently from arms/*/per_site.jsonl (thr0.9, ocean mask on). Everything is PROVISIONAL and nothing is public.

## What ran (driver log runs/2026-11-29_r4/driver.log)
- pilot_0 (seed 0) and pilot_1 (seed 1): round 3 recipe with about 2x crops (labels v5 pilot crops, 340 positions, 2018/19-2022/23). Peak RAM 2.4 GB. The seed 2 run was skipped at the overnight deadline.
- pilotad_0: pilot data plus the REMA adapter. By design it gets points only (no paper16), so it cannot pass the gate. pilotad_1 and pilotad_2 were skipped at the deadline.
- Ensembles: pilot_ens (mean of seeds 0 and 1) and pilot_dlrens (0.5 DLR + 0.5 pilot_ens). Driver finished 05:35 PT.

## Paper16 (DLR's 16 test sites, pixel F1). Reference: DLR released 0.8811
| arm | paper16 F1 | vs DLR, diff [95% CI] |
|---|---|---|
| pilot_0 | 0.8635 | seed-mean -0.0176 [-0.0518, 0.0039] |
| pilot_1 | 0.8634 | (included in the seed mean) |
| pilot_ens | 0.8635 | -0.0176 [-0.0517, 0.0040] |
| pilot_dlrens | 0.8806 | -0.0005 [-0.0129, 0.0120] |
Pilot compared with round 3 on the same sites: 0.8635 vs 0.8762, diff [-0.0297, -0.0052]. That is **significantly worse** than round 3.
The seed and ensemble F1s match to 4 decimals but their raw counts differ (for example TP 402250, 402389, 402354), so this was checked and is not a bug.

## Held-out points (n=243, AI/consensus labels, not human-checked)
pilot 0.9554 vs DLR 0.9412: diff 0.0142 [-0.0488, 0.0816], no detectable difference.

## Public models (paper13)
The pilot beats Moussavi-2020, Corr-2022, Stokes-2019, the NDWI-ice 0.25 rule and Chudley-2026 on paper13, with CIs above 0 (pilot_ens vs Stokes: CI 0.016-0.30 at the Bonferroni level, so not significant there). On held-out points it is NOT better than Moussavi, Corr or Stokes.

## Trusted test set v2 (rules fixed before scoring, labels/trusted_v2/RULES.md; still not ground truth)
- label_full, all: n 217 points, 28 lakes. DLR 0.9492, pilot 1.0, r3 0.9825. Pilot vs DLR +0.0508 [0.0, 0.125], no detectable difference.
- label_noPL (headline, PL-free) on Nivlisen: DLR 0.902, pilot 1.0, diff [0.0, 0.24], no detectable difference. Baudouin-W and Riiser were skipped (too few lakes). Many arms score 1.0, so the set is still close to saturated: there are too few lake points (28-29).

## Gate (pre-declared): FAILED
No r4 arm reaches paper16 >= 0.8811. No win against DLR. DLR released is still the best model on DLR's own sites. Adding about 2x more AI/consensus crops made things worse than round 3, so extra weak labels on CPU are not the limiting fix.

