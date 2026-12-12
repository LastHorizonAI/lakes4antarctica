# TerraMind feasibility arm (MMLE-6 Part 2), scored with the shared harness, Dec 10, 2026 PT

Arm: frozen TerraMind-1.0-tiny encoder (IBM/ESA, Apache-2.0, HF revision 2b5ac0a) plus a light conv head, 3 seeds
(runs/2026-12-09_TerraMind_tiny_head/head_seed{0,1,2}.pt, trained Dec 9 on DLR training tiles plus labelset_v4 Nivlisen train points;
no paper16, held-out block or Riiser data). CPU only, $0.
Scoring run: runs/2026-12-10_TerraMind_tiny_head/ (summary.json, per_site.jsonl, points.json, compare_vs_DLR.json, command.txt).
Git at run: 5bf6d95, git_dirty_at_run = false. RAM: runmon peak 2.19 GB (limit 4 GB), harness self-reported 2.29 GB. Wall 552 s.
All F1/IoU below are at p > 0.9 with the ocean/coastline mask on paper16; point sets use the centre pixel of the 480 crop.

## Per-seed results (recomputed independently from per_site.jsonl / points.json, pooled counts)

| set | seed 0 F1 / IoU | seed 1 F1 / IoU | seed 2 F1 / IoU | mean F1 / IoU | DLR released F1 / IoU |
|---|---|---|---|---|---|
| paper16 (16 sites) | 0.7988 / 0.6650 | 0.8122 / 0.6837 | 0.8065 / 0.6758 | 0.8058 / 0.6748 | 0.8811 / 0.7875 |
| heldout (204 pts, 48 blocks, AI labels) | 0.8000 / 0.6667 | 0.9167 / 0.8462 | 0.8529 / 0.7436 | 0.8565 / 0.7521 | 0.9620 / 0.9268 |
| unseen Riiser (148 pts, 42 blocks, 24 lake, AI labels) | 0.0800 / 0.0417 | 0.0800 / 0.0417 | 0.1538 / 0.0833 | 0.1046 / 0.0556 | 0.4082 / 0.2564 |
| trusted v2 (113 of 227 pts, 36 blocks) | 0.8333 / 0.7143 | 0.9231 / 0.8571 | 0.8947 / 0.8095 | 0.8837 / 0.7937 | 0.9302 / 0.8696 |

Independent recompute matches summary.json for every seed and set.

## Paired vs DLR released (site bootstrap on paper16, 5 km block bootstrap on point sets, 20,000 resamples, seed 0)

| set | diff (TM - DLR) | 95% CI | Bonferroni 99.17% CI | verdict |
|---|---|---|---|---|
| paper16 | -0.0753 | [-0.2061, -0.0365] | [-0.2685, -0.0266] | worse |
| heldout | -0.1055 | [-0.1734, -0.0353] | [-0.1982, -0.0095] | worse |
| unseen | -0.3035 | [-0.4640, 0.0000] | [-0.5273, 0.1333] | no detectable difference |
| trusted | -0.0465 | [-0.1227, 0.0501] | [-0.1499, 0.1109] | no detectable difference |

## Gate (pre-declared in summary.json)
Non-inferior requires EVERY seed's paper16 F1 >= 0.8811: seed 0 0.7988, seed 1 0.8122, seed 2 0.8065, all below. Non-inferior: NO.
Win requires CI > 0 vs DLR and every public baseline on paper16 AND heldout AND unseen: not met.
Harness verdict: **FAIL (inferior on paper16)**.

## Is the input scaling or band mapping to blame?
Checked, because probabilities could have been degenerate. They are not:
- Point probabilities span the full range (seed 0: 69% < 0.1, 15% > 0.9). Held-out lake points have median p 0.98 and non-lake 0.01.
- The 6 bands map to TerraMind's BLUE, GREEN, RED, NIR_BROAD, SWIR_1, SWIR_2, and our means/stds equal TerraTorch 1.2.15's
  v1_pretraining_mean/std at those indices (1503.317, 1718.197, 1853.910, 3083.234, 2424.884, 1857.648).
- The encoder backbone does not normalise internally, so we normalise once. Training and scoring use the same norm_bands().
- Lowering the threshold does not rescue it: best paper16 F1 over thresholds 0.5-0.99 is 0.811 (seed 0), 0.814 (seed 1), 0.817 (seed 2).
Unverified: whether TerraMind's L2A pre-training data carried the +1000 processing-baseline offset. Our caches are offset-resolved
(off = 0). Even so, the head's full-resolution skip takes the same 6 normalised bands as input, so the head can learn any fixed offset.
Conclusion: the gap looks like real model behaviour, not a plumbing bug.

## Where it fails
- paper16: lower than DLR on every one of the 16 sites for every seed. The losses are recall (pooled R 0.70-0.75 vs DLR 0.90;
  precision 0.89-0.94 vs DLR 0.87). Worst sites: Hull-1-1 (0.00-0.07), LarsenC-1-2 (0.10-0.17), Abbott-1-1 (0.21-0.37).
- unseen Riiser: finds 1, 1 and 2 of 24 lake points vs DLR 10. Riiser lake points are spectrally bright and close to non-lake ice
  (median red DN 7849 vs 8992), so this is a hard transfer case for DLR too (DLR 0.41).

## Complementarity
None found. It does not beat DLR on any site or set, its errors are the same kind (missed lakes) and worse, and there is no set where its CI is above 0.

## Recommendation
**Drop TerraMind and stay on the DLR fine-tune plus human-checked labels.** It fails the gate on every seed and is significantly worse
than DLR on paper16 and heldout. It does not complement DLR anywhere.
Limits: heldout and unseen use AI labels, not human ground truth. Trusted covers 113 of 227 points (same as the DLR run).
Unseen has only 24 lake points, so its CI is wide.
