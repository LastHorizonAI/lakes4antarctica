# Step 3 fine-tune run status (America/Vancouver)
- 07:55 PST: split_v1.json sha256 verified (4e74245b…0aa4). testset_A (released, via feature cache) = 0.881 F1 16 sites, identical to baseline.
- cache: test (17 sites), replay (108 DLR train crops) done; points stage running (PID 1201018, started 07:21, not mine to kill).
- ft_train.py: val early stopping now uses AI labels only (human labels only in train blocks). Tests added.
- NEXT: when points stage finishes -> `nohup scripts/run_ft_all.sh runs/2026-11-28_ft "0 1 2" > runs/2026-11-28_ft/driver.log 2>&1 &`
  (resumable: skips finished seeds/evals). Then ft_compare -> compare.json; write README/CHANGELOG; GPU note.
- 07:48-07:59: PID 1201018 stalled ~11 min on an S3 socket (no GDAL timeout), then resumed; finished 08:15 (peak 2.06 GB).
  GDAL HTTP timeouts added (3f7f943). Points rerun with WindowError fix filled 22 gaps: 886/886 crops cached.
  Crop-centre A prob vs map prob: mean |diff| 0.018; 22/820 disagree at 0.9 (tile overlap/edge context).
- Smoke: 1.25 s/step, 2.08 GB peak.
- 08:18 started driver PID 1250073: `nohup scripts/run_ft_all.sh runs/2026-11-28_ft "0 1 2"` -> driver.log (resumable; rerun same cmd if interrupted).
