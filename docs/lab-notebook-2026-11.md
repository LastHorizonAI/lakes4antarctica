> **Historical lab notebook (Nov 2026), kept for provenance.** It is superseded by the top-level README. Commands and paths in it assume the original internal layout and the older Python 3.10 environment; use the README and Makefile to reproduce. Internal reviewer = an independent internal check of our work.

# Lakes4Antarctica reproduction (Last Horizon, phase 1)

CPU-only, $0, no accounts. Re-runs DLR's released Sentinel-2 U-Net for supraglacial lakes (SGL) on DLR's
published test labels, then maps Nivlisen ice shelf for the 2023/24, 2024/25 and 2025/26 melt seasons.
Nothing here is published. Prepared by Last Horizon, 27-28 Nov 2026 (America/Vancouver).

## Sources (verified 2026-11-27)

| What | Where | Version / checksum | Licence |
|---|---|---|---|
| Paper | Koehler, Baumhoer, Wouters, Lhermitte, Dietz, "Advancing supraglacial lake mapping in Antarctica: A deep learning approach using Sentinel-2 imagery", *Environmental Data Science* (2026), doi:10.1017/eds.2026.10065 (preprint doi:10.33774/coe-2025-6svt4) | Supplementary zip `S263446022610065Xsup001.zip` md5 d972253f00192d5624c9aa3d0d546088 (Table S3 = per-site metrics) | journal OA (not re-checked) |
| Code | Zenodo doi:10.5281/zenodo.17467230 (concept 10.5281/zenodo.17467229), "The PolarLakes Workflow", v1.0.0, 2025-11-03, `polarlakes-main.zip` | md5 de7c73433c8237109c5e7538535437cc; zip comment = git commit **d7df56b24c8a49e60c62cb0f0274568f35d907e4** of github.com/celiabaumhoer/polarlakes (GitHub repo itself returns 404 / not public on 2026-11-27) | MIT in repo `LICENSE`; Zenodo record says CC-BY-4.0 |
| Weights | same record, `checkpoints-polarlakes.zip` (524,152,117 B, md5 edf464beabf2da6ba918ddd0ecb78585), member `checkpoints/model_I090_4L_V29_11_E50.25-0.06.h5` | 111,289,840 B, CRC32 0x65b44385 (matches zip directory), md5 e55b88b97b38e0cbaba2902fcc3a58bb, sha256 ee43171c…505177 | as code |
| Labels | Zenodo doi:10.5281/zenodo.15723722 (concept 10.5281/zenodo.15723721) v1.0.0, 2025-06-23, `SGL-S2-train-test-data.zip` | md5 0606fb91fa07a4bf4ce0a3707b68ceb9 (31 train + 17 test label GeoTIFFs, EPSG:3031, values 0/1) | CC-BY-4.0 |
| Annotation rules | same record, `SGL_annotation_rules.pdf` | md5 0dee6a92c5ccc0eddac35396a2e1565a | CC-BY-4.0 |
| Nivlisen AOI + PolarLakes 2023/24 rasters | DLR PolarLakes, doi:10.15489/uiusp1di1i62, https://download.geoservice.dlr.de/POLARLAKES/files/Nivlisen/ | copied from `(internal working folder)/polarlakes_nivlisen/` (fetched earlier the same evening) | CC BY 4.0 |
| Imagery | Element84 Earth Search v1 `sentinel-2-l2a` COGs (AWS open data); Planetary Computer `sentinel-2-l2a` (anonymous SAS) for Hull and Abbott; Google Cloud public bucket `gcp-public-data-sentinel-2` L1C + ESA Sen2Cor 2.8.0 (step.esa.int, no login) for Enderby | per-scene IDs in `runs/.../metrics.json` and `maps/*/<date>.json` | Copernicus free & open |

The paper's data-availability statement points only to the labels; code and weights live in the PolarLakes record.
The weights file name matches the paper's model selection (epoch 25 of 50, val loss ~0.06, paper Fig. 5),
but DLR does not state explicitly that this file is the exact model scored in Table 3 (**unverified**).

## Environment

- **Default since 2026-11-28: Python 3.12.16, `envs/venv312`** (TensorFlow 2.19.1 CPU + tf-keras 2.19.0), lock
  `envs/requirements-py312-lock.txt`. See "Environment security / rebuild" below.
- Original: Python 3.10.22 (uv-managed), `envs/venv`, pinned by `envs/requirements-lock.txt` (sha256 ad5521d0…5c61).
  **TensorFlow-CPU 2.14.0 / Keras 2.14** (the upstream model is Keras `.h5`; no PyTorch involved), numpy 1.26.4,
  rasterio 1.4.4 (GDAL 3.10.3), geopandas 1.1.4, pytest 8.4.2. 8-core Intel Xeon, 15 GB RAM, no GPU.
- Rebuild: `uv venv --python 3.10 envs/venv && uv pip install --python envs/venv/bin/python -r envs/requirements-lock.txt`
- Sources: `bash scripts/fetch_sources.sh` (downloads/verifies code zip, labels, rules, weights by md5).
- Our code: git repo in this folder (large data is git-ignored; checksums above and in `maps/*/MANIFEST.json`).

## Layout

```
upstream/polarlakes/     pinned upstream code (unzipped Zenodo zip, commit d7df56b), git-ignored
data/                    labels, weights, AOI, PolarLakes reference rasters, paper supplement, Sen2Cor + Enderby L1C/L2A
envs/                    requirements-lock.txt (+ venv, ignored)
src/l4a/                 our package: stac.py, preprocess.py, model.py, tiling.py, masks.py, metrics.py, local.py
scripts/                 run_testset.py, score_run.py, nivlisen_scenes.py, map_nivlisen.py, compare_polarlakes.py,
                         summarize_maps.py, run_all_maps.sh, fetch_sources.sh
runs/2026-11-27_baseline_testset/   per_site.jsonl, metrics.json, logs, per-site prediction GeoTIFFs (ignored)
maps/<season>/           per-date lake masks, probability, SCL cloud, quick-looks, JSON; season union + MANIFEST
tests/                   pytest suite
```

## What our pipeline does (and where it differs from upstream)

Follows `polarlakes/core/inference/sentinel2.py` + `preprocessing/sentinel2.py`:
inputs [B03, B04, SWI=(B02−B11)/(B02+B11), AWEInsh=4(B03−B11)−0.25·B08+2.75·B12] (as coded upstream), B11/B12
bilinearly upsampled to 10 m, z-score with upstream's hard-coded mean/std, NaN→0, 480×480 tiles with 100 px overlap,
mean of overlaps, threshold 0.9 (and 0.99), sieve < 3 px (rasterio, 4-connected), output reprojected (nearest).
Deviations, all deliberate and documented:
1. **Imagery**: L2A from public COG catalogues (ESA-processed, Planetary-Computer-processed, or our own Sen2Cor 2.8
   for Enderby) instead of DLR's own Sen2Cor runs (`N9999` products for Enderby, Nivlisen, Abbott). Windows are read
   around each site with a 480 px context margin instead of whole scenes.
2. **BOA offset**: Earth Search's `earthsearch:boa_offset_applied` / `raster:bands.offset` are known to be wrong for
   some items (Element84/earth-search issues #9, #66, #71). We decide per scene from the data (share of B11 DN < 1000;
   see `stac.decide_offset`). All test scenes and all Nivlisen scenes came out as "offset already removed" (no −0.1).
   NB: the earlier prototype in `(internal working folder)/scripts/pipe.py` subtracts 0.1 whenever the catalogue says −0.1,
   which double-applies the offset on baseline ≥ 04.00 Earth Search items (Nivlisen 2018, GeorgeVI 2024, LarsenC 2023,
   and every 2023-2026 Nivlisen scene). Do not use numbers produced with that script.
3. **No in-strip missing-pixel interpolation** (upstream interpolates DN=0 holes inside the swath; we leave them NaN→0).
4. **No TanDEM-X slope/altitude mask**: the released DEM-mask rasters are tagged EPSG:32742, and reading them as
   EPSG:3031 fails a point check (e.g. Roi Baudouin and Amery shelves come out "masked", Larsen C is outside all four
   quadrants), so their true georeferencing is unknown. Not applied anywhere.
5. **Coastline mask**: upstream rasterises the 2018 DLR coastline without reprojecting it to the scene CRS; we clip it
   in EPSG:3031 then reproject (and `make_valid` the polygon). The paper used date-matched IceLines fronts instead.
   Test-set scores are reported with and without it (only Hull is affected).

## Step 1 result: baseline on DLR's own test set

Run `runs/2026-11-27_baseline_testset/` (started 2026-11-27 23:34, Enderby/Abbott finished 2026-11-28 00:05 PST).
Test set = the 16 sites of the paper's Fig. 6 / Table S3 (8 scenes). The label zip/spreadsheet also has a 17th site,
**LarsenC-2-1 (2023-01-13)**: it is listed as a test scene in the paper's Supp. Table S1 (note there: "Extremely influences the overall accuracy assessment") but is excluded from the paper's accuracy tables (Table 3 / Table S3); we score it separately. All 16 + 1 sites were run in full
(no subsetting). Metrics are pixel-pooled over sites, as the paper does ("all scenes combined").

| 16 paper sites, p > 0.9, no coastline mask | Precision (UA) | Recall (PA) | F1 | IoU |
|---|---|---|---|---|
| **Our rerun** | 0.865 | 0.901 | **0.883** | 0.790 |
| Paper Table 3 | 0.912 | 0.915 | **0.913** | (0.840, derived) |

| p > 0.99 | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Our rerun | 0.983 | 0.664 | 0.793 | 0.657 |
| Paper Table 3 | 0.982 | 0.794 | 0.878 | (0.783, derived) |

- Site-bootstrap 95% interval of our pooled F1 (p > 0.9): 0.781–0.929. With the coastline mask: F1 0.881.
- Check on our scoring: rebuilding the paper's pooled numbers from Table S3 per-site precision/recall and the lake
  pixel counts of the released labels gives P 0.9116 / R 0.9148 / F1 0.9132 — the paper's Table 3 exactly — so the
  labels and pooling are the same as DLR's. IoU for the paper is derived this way, not published.
- Per-site F1 (p > 0.9) ours vs paper: Abbott 0.717/0.823, Enderby-1-1 0.733/0.870, -1-2 0.649/0.727, -1-3 0.714/0.802,
  GeorgeVI-7-1 0.884/0.878, Hull-1-1 0.519/0.625, Hull-1-2 0.613/0.539, LarsenC-1-1 0.524/0.624, LarsenC-1-2 0.253/0.452,
  Moscow-1-1 0.880/0.893, -1-2 0.815/0.841, Nivlisen-1-1 0.961/0.956, -1-2 0.903/0.915, Roi-1-1 0.781/0.783,
  Roi-1-2 0.845/0.902, Roi-1-3 0.976/0.978. LarsenC-2-1 (in Table S1, excluded from the accuracy tables): 0.524.
- Reading: within ~0.03 F1 of the paper at p > 0.9; the gap is larger at 0.99 (our probabilities are less confident),
  consistent with an input-distribution shift from different L2A processing. Largest gaps are the scenes where DLR
  used its own Sen2Cor runs (Enderby, Abbott) and the hard LarsenC/Hull sites. Nivlisen sites reproduce well.
- Paper inconsistency found: Sec. 3.1 text says GeorgeVI-7-1 scored 0.95 at 99%; Table S3 says 0.846.

### Why the internal reviewer's parallel run reports F1 0.867 (14 sites) and we report 0.881 (16 sites)

Both at p > 0.9 with the coastline mask, same DLR labels (lake-pixel totals match site by site), same pooling.
The difference has two parts: **which sites** and **the inputs**.
- **Sites.** the internal reviewer has 14 sites: 13 paper sites (no Enderby ×3, which has no account-free L2A; we made it with
  local Sen2Cor) **plus LarsenC-2-1**, which is in the label zip and Supp. Table S1 but excluded from the paper's accuracy tables. Our 16 = all sites in those tables; LarsenC-2-1 is scored
  separately. LarsenC-2-1 is a big site (57.7 k lake px) and weighs heavily in a pixel-pooled score.
- **Inputs.** the internal reviewer's `pipe.py` double-applies the −0.1 BOA offset on Earth Search baseline ≥ 04.00 items
  (verified: their stored B03 over the Nivlisen core on 2024-01-12 is 0.774 median vs our 0.864; median
  difference −0.097; DLR's training mean for B03 is 0.879). That affects GeorgeVI-7-1, Nivlisen-1-1/-1-2 and LarsenC-2-1.

| Pooled F1 @0.9, ocean mask (P / R / F1) | ours | the internal reviewer |
|---|---|---|
| 16 paper sites | 0.865 / 0.897 / **0.881** | n/a (no Enderby) |
| 13 paper sites (common set) | 0.891 / 0.913 / **0.902** | 0.909 / 0.862 / **0.885** |
| 14 sites = 13 + LarsenC-2-1 (the internal reviewer's set) | 0.759 / 0.919 / **0.831** | 0.873 / 0.862 / **0.867** |

- Same sites, our pipeline is +0.017 F1 better on the 13 common paper sites, via recall: offset-affected sites ours vs
  the internal reviewer: Nivlisen-1-1 0.961 vs 0.926, Nivlisen-1-2 0.903 vs 0.857, GeorgeVI-7-1 0.884 vs 0.802.
- Adding Enderby (our hardest sites, 0.65–0.73) takes us from 0.902 to 0.881.
- On LarsenC-2-1 the offset bug *helps*: ours 0.524 (55.7 k TP, **99.2 k FP**, 2.0 k FN) vs the internal reviewer 0.751
  (24.9 k FP). The darker inputs make the model more conservative, which cuts the FP on what looks like slush at
  this site. So on the internal reviewer's 14-site set our pipeline scores *lower* (0.831). LarsenC-2-1 is excluded from DLR's accuracy tables.
  It is the main failure mode to look at in Step 3 (slush and wet snow).
- Without the coastline mask: ours 0.883 (16) / 0.904 (13) / 0.833 (14); the internal reviewer 0.886 (13) / 0.868 (14).
- Script: the numbers above come from `runs/2026-11-27_baseline_testset/per_site.jsonl` and
  `(internal working folder)/step1/step1_metrics.json`. the internal reviewer at 0.99: F1 0.763 (14 sites); ours 0.793 (16).

## Step 2: Nivlisen maps (full DLR AOI, 10 m, 2023/24–2025/26)

Run 2026-11-27/28 (`bash scripts/run_all_maps.sh`, one process per date, block-wise, finished 2026-11-28 01:34 PST).
Full table with item IDs: `maps/SUMMARY.md`; per-date JSON + SHA-256 in `maps/<season>/`, `maps/MANIFEST.json`.
Only Sentinel-2B passes over Nivlisen in the catalogues for these seasons (S2A/S2C: no items).

| Season | Date | AOI covered | SCL cloud | Lake km² |
|---|---|---|---|---|
| 2023/24 | 2023-12-29 | 77.8% | 12.9% | 1.02 |
| | 2024-01-12 | 100% | 3.1% | 6.58 |
| | 2024-01-22 | 100% | 6.2% | 18.93 |
| | 2024-02-27 | 79.9% | 4.2% | 19.14 |
| | **union** | 100% | | **36.26** (max single 19.14) |
| 2024/25 | 2024-12-27 | 100% | 0.1% | 22.15 |
| | 2025-01-16 | 100% | 1.9% | 119.70 |
| | 2025-02-05 | 100% | 2.7% | 117.26 |
| | 2025-02-25 | 100% | 3.8% | 89.24 |
| | **union** | 100% | | **191.85** (max single 119.70) |
| 2025/26 | 2025-12-12 | 100% | 15.1% | 18.92 |
| | 2025-12-28 | 77.8% | 7.1% | 64.50 (22.40 under SCL cloud) |
| | 2026-01-07 | 79.1% | 0.4% | 112.13 |
| | 2026-01-17 | 79.4% | 24.9% | 63.21 |
| | **union (4 dates)** | 100% | | 165.48 (superseded: lower bound, before the two late scenes below) |
| 2026-01-31 | haze/thin cloud (SCL cloud 67%) | 100% | 123.76 | added later |
| 2026-02-20 | haze/thin cloud (SCL cloud 58%) | 100% | 8.11 | added later |
| | **union (6 dates)** | 100% | | **206.45 PROVISIONAL, still a lower bound** (no clear full-coverage peak scene) |

Outputs per date: `<date>_lakes090.tif` (0/1, 255 = no data/outside AOI), `_prob.tif`, `_cloudscl.tif`,
`_quicklook.png`, `<date>.json`; per season `season_max_lakes090.tif` + `season.json`.

**Caveats.** (1) The 2025/26 dates after 12-12 cover only 78–79% of the AOI (the eastern part is missing), and
late Jan–Feb 2026 had no usable scene (every candidate was SCL-cloudy), so the 2025/26 peak is probably missed.
(2) "Union" means the maximum extent over 4 dates, not a full season. Single dates are snapshots. (3) SCL cloud is
unreliable over snow: on 2025-12-28 the quick-look shows clear, real lakes under the "cloud" (22.4 km²). It
is reported but not masked. (4) There is no DEM/slope mask (released mask georeferencing is unresolved), and the
ocean mask is a 1.5 km buffer of the 2018 DLR coastline. (5) Slush, wet snow and lid-frozen lakes are the model's
known weak spots (see LarsenC-2-1 above). Rock and shadow near the Schirmacher Oasis can give false positives.
(6) Only the released model is used here; there are no Nivlisen-specific accuracy numbers beyond the checks below.

**Check 1: DLR PolarLakes 2023/24 (S1+S2 bi-weekly maximum extent)** (`maps/polarlakes_comparison.json`):
IoU 0.28 (12-29, tiny areas), 0.58 (01-12), 0.43 (01-22), 0.69 (02-27). Our 4-date union is 36.3 km² vs
PolarLakes `sum_2024.tif` (any lake in 2023/24) 47.58 km² (IoU 0.527; 80% of our lake area lies inside it,
and ours covers 61% of it); vs the union of the six bi-weekly `bw_*.tif` files 45.07 km² (IoU 0.551; 80% / 64%). DLR's
`stats.csv` disagrees with its own rasters for 2024-01-01 (9.99 vs 6.96 km² in the raster).

**Check 2: the internal reviewer's 30 km core-area dates** (`scripts/crosscheck_reviewer.py` → `maps/crosscheck_reviewer.json`;
our map resampled onto their 3000×3000 grid, common valid pixels only). This covers the 6 dates both runs mapped:

| Date | Ours in core km² | the internal reviewer km² | the internal reviewer/ours | IoU | the internal reviewer inside ours |
|---|---|---|---|---|---|
| 2024-01-12 | 5.96 | 3.80 | 0.64 | 0.64 | 99.8% |
| 2024-01-22 | 16.02 | 9.85 | 0.62 | 0.60 | 98.7% |
| 2024-12-27 | 12.94 | 8.99 | 0.69 | 0.69 | 99.2% |
| 2025-01-16 | 82.10 | 66.29 | 0.81 | 0.80 | 99.4% |
| 2025-02-25 | 60.68 | 23.98 | 0.40 | 0.40 | 100% |
| 2025-12-12 | 15.10 | 9.51 | 0.63 | 0.62 | 99.4% |

Their lakes are almost exactly a subset of ours, and they find 40–81% of our area. That fits the offset bug: darker
inputs → lower probabilities → fewer pixels pass 0.9. On their own blind AI-visual points (dates both mapped,
non-unsure; `maps/reviewer_points_score.json`), held-out n=80: ours 1 error (1 FP), theirs 1 error (1 FN). All 127:
ours 2 errors (2 FP), theirs 4 (4 FN). In their "uncertain" stratum (where the maps differ), 4 points labelled lake
are all lake in ours and none in theirs; 2 of 23 labelled not-lake are lake in ours. The points were sampled from
their model's output and are AI-labelled, so this is indicative, not proof. **Their Nivlisen areas and season
totals should be treated as biased low** until rerun without the double offset.

**Update 2026-11-28 02:10: the internal reviewer confirmed the bug and re-ran with fixed inputs** (`(internal working folder)/step2_fixed/`,
read-only). Against those maps (`REVIEWER_STEP2=step2_fixed`, `maps/crosscheck_reviewer_fixed.json`), on the same 6 dates:
IoU 0.879 / 0.895 / 0.901 / 0.928 / 0.923 / 0.879 (2024-01-12, 01-22, 12-27, 2025-01-16, 02-25, 12-12). 97–98% of
their lakes are inside ours and 90–95% of ours inside theirs. Our core areas are 2–7% larger (6.02 vs 5.65,
16.02 vs 15.07, 12.94 vs 12.31, 82.22 vs 79.56, 60.68 vs 59.66, 15.10 vs 14.06 km²). The pre-fix table above is kept
as the record of the bug's effect. the internal reviewer's fixed 13-site test F1 is now 0.902 (= ours), and LarsenC-2-1 is 0.508
(ours 0.524). Their fixed core season unions are 40.7 / 118.6 / 67.5 km². The core box holds 58–91% of our
full-AOI lake area, so core-only numbers also understate shelf-wide totals.

Reproduce:
```
envs/venv/bin/python scripts/nivlisen_scenes.py      # candidate acquisitions + SCL cloud screen -> maps/scene_candidates.json
bash scripts/run_all_maps.sh                          # 4 dates per season -> maps/<season>/ (~7-20 min per date on 8 CPUs)
envs/venv/bin/python scripts/compare_polarlakes.py    # 2023/24 overlap with PolarLakes
envs/venv/bin/python scripts/crosscheck_reviewer.py    # overlap with (internal working folder)/step2 (read-only)
envs/venv/bin/python scripts/score_reviewer_points.py  # the internal reviewer's AI-visual points (indicative)
envs/venv/bin/python scripts/summarize_maps.py        # maps/SUMMARY.md + MANIFEST.json
```
Memory: about 2.5–6 GB peak per date process (block-wise 3×3 + 480 px margin, fixed-batch `predict_on_batch`).
Run one date at a time on this 15 GB shared box.

## Environment security / rebuild (tfenv advisories)

- Our pipeline does **not** use `(internal working folder)/tfenv`. It uses `envs/venv`, but that env was frozen from the same
  pins, so it carries the same issues: `pip-audit` (2026-11-28) finds 69 advisories (keras 23, pillow 42, protobuf 2,
  pytest 2).
- Exposure is low. These are offline batch jobs on public data, and the only model file is DLR's md5-checked `.h5`.
  No service is exposed. Still, the keras advisories concern loading model files, and Step 3 will create and load new `.h5`
  checkpoints, so fix this before Step 3.
- **Candidate built and checked:** `envs/venv312`, Python 3.12.16, tensorflow 2.19.1 (CPU), tf-keras 2.19.0 (Keras 2
  API for the `.h5`; `l4a/__init__.py` sets `TF_USE_LEGACY_KERAS=1`), numpy 2.1.3, pillow 13.0.0,
  protobuf 5.29.6, pytest 9.2.0, rasterio 1.4.4. Lock: `envs/requirements-py312-lock.txt` (sha256 d7bc8b37…0fed6),
  inputs: `envs/requirements-py312-candidate.in`. `pip-audit`: **no known vulnerabilities**. Pytest: 20/20.
  Regression (`runs/2026-11-28_env312_check/`): GeorgeVI-7-1 and Nivlisen-1-2 confusion counts are **identical**
  to the old env. Probability max |diff| is 4.9e-4 (float16 storage step), and the mean is ~1e-9.
- **2026-11-28: venv312 is now the default** (`scripts/run_all_maps.sh`, `scripts/run_shelf_maps.sh`, all new
  runs). Full 17-site rerun `runs/2026-11-28_env312_full_testset/` (peak RSS 3.79 GB): 16/17 sites have identical
  confusion counts. On Roi-1-2, one pixel out of 2,977,920 flips to lake at p > 0.9 (fp 27,139 → 27,140; a float
  rounding difference at the threshold; at 0.99 the counts are identical). Every reported number in `metrics.json`
  (P/R/F1/IoU to 4 dp, bootstrap CIs, per-site scores) is identical; only that one count differs. Stored
  probabilities differ by at most 4.9e-4 (float16 step). The old `envs/venv` is kept unchanged (lock
  `envs/requirements-lock.txt`) and reproduces the 2026-11-27 baseline exactly.
- Rebuild: `uv venv --python 3.12 envs/venv312 && uv pip install --python envs/venv312/bin/python -r envs/requirements-py312-lock.txt`

## Step 3 prep status (2026-11-28, Vancouver time) - nothing trained

**All lake areas are PROVISIONAL** until a human spot check passes (`maps/SUMMARY.md`; km2, p>0.9, season = union of the
processed dates, so a lower bound of the seasonal maximum):

| Shelf (AOI km2) | 2023/24 | 2024/25 | 2025/26 |
|---|---|---|---|
| Nivlisen (2,643.6; 4/4/6 dates) | 36.26 | 191.85 | 206.45 (lower bound: dates cover only ~78% of the AOI, last two are hazy) |
| Riiser-Larsen (1,123.4; 2 dates each) | 0.82 | 0.66 | 0.08 |
| Roi Baudouin W (1,215.8, clip) | 2.43 | 24.34 | 33.83 |
| Roi Baudouin E (2,058.5, clip) | 3.97 | 534.50 | 485.13 |

(Baudouin-E 2024/25 and 2025/26 are huge: quicklooks show real ponded water over most of the shelf front; many pixels are
probably slush - exactly what the spot check should test.)

**Label set v1** (`labels/labelset_v1.csv/.geojson`, 902 points): 602 of ours (Nivlisen 188, Riiser 177, Baudouin 237 =
W 98 + E 139; 2023/24 180, 2024/25 192, 2025/26 230) + the internal reviewer's 300 Nivlisen points (their sampling, old-input strata).
Sampled blind from our corrected maps, stratified: model lake L 148, uncertain U 170, background B 110, hard cases 154
(cloud edge 49, frozen/drained lake 48, rock edge 23, ESA-water disagreement 22, shadow 12) and the internal reviewer disagreement 20.
17 sampled points were dropped (no chip at the swath edge, or inside an excluded test-site block): `labels/dropped_points_v1.csv`.
**All labels are AI-only** (an AI assistant visual, blind, one pass; `labels/labels_ai_visual_v1.txt`, column `labeller`);
`human_label` is empty everywhere. Our 602 AI labels: lake 91, not lake 329, unsure 182 (counts below). No human label exists yet:
the internal reviewer's 30-point pack (`(internal working folder)/valid/human_spotcheck_key_2026-11-28.json`) was never answered.

**Frozen split** `labels/split_v1.json` (5 km blocks, made before any sampling/training, read-only, sha256
`f349708a29fbacf4d15f377c6d472fff80fafc6c300545f882520d08ca1bff58` in `labels/split_v1.json.sha256`; verify with
`sha256sum -c`). Blocks: held-out 96, val 31, train 169, excluded_testsite 35 (blocks touching DLR test-site footprints, never
sampled). Our 602 points: train 361, val 63, held-out 178. Held-out blocks must never be used for training, threshold
choice or early stopping.

**Warning signal (AI labels, provisional):** of the model-lake (p>0.9) points, the AI labeller called lake/unsure/not lake: Nivlisen 16/24/1 of 41, Baudouin 43/16/7 of 66, but Riiser-Larsen only 14/6/21 of 41 - the U-Net probably over-predicts on Riiser-Larsen (tiny areas, so low impact on totals, but a prime target for fine-tuning and for the spot check).

**Threshold calibration** (`labels/threshold_calib_v1.json`; train+val blocks only, AI labels, unsure dropped, stratified
sample so not area-weighted): val-only n=46 has just 4 lakes (useless); train+val (our points) n=305 (65 lakes) F1 0.742 at 0.9,
0.766 at 0.95, 0.767 at 0.7; with the internal reviewer's points n=365 (96 lakes) 0.824 at 0.9, 0.845 at 0.95. Differences are within noise,
so **keep 0.9** (precision/recall trade: higher thresholds cut FP, add FN).

**Spot-check pack** (one, 50 points): `spotcheck/2026-11-28/` (`spotcheck_sheet.png`, `spotcheck_answers.csv`, `README.md`,
hidden `spotcheck_key.json`); score with `scripts/score_spotcheck_v1.py`.

## Step 3 plan (fine-tune DLR weights, CPU, $0; nothing started)

Based on `(internal working folder)/step3/HANDOFF.md`, with corrections from this run:
0. **Fix inputs first.** the internal reviewer's step2 features (`step2/*.npz feat`), their test-set features (`step1`), their
   fine-tune B and their teacher probabilities all carry the double −0.1 offset. Regenerate training/eval features with
   `l4a` (decide_offset) before any fine-tuning. B's −0.015 result was measured on shifted inputs. The point
   *labels* (geographic, visual) stay usable, but the sampling strata were drawn from the biased model.
   Rebuild the env (above) first.
1. **Evaluation frozen up front.** (a) The 16 paper sites through our pipeline (site bootstrap, paired with the
   baseline A = 0.881 / 0.793), LarsenC-2-1 reported separately. (b) the internal reviewer's held-out blocks
   (`valid/heldout_blocks.json`, 18 of 36 5-km blocks, seed 42) plus new held-out blocks on the new shelves, decided
   by block before training. Use a block bootstrap. Say "better" only if the paired-difference 95% CI excludes 0. Exclude
   Nivlisen-1-2's footprint from training.
2. **Labels, ≥600 points on ≥3 shelves before training.** Nivlisen (we have 12 dates), plus Roi Baudouin and
   Amery or Riiser-Larsen (pick 2–3 clear dates each with `nivlisen_scenes.py` generalised to an AOI). Sample
   stratified by *our* corrected model (lake / uncertain 0.3–0.9 / background) plus deliberate hard cases (slush,
   lid-frozen, shadow, cloud edge, the LarsenC-2-1 slush type). Label blind using the internal reviewer's contact-sheet workflow.
   Add a **human spot-check of ≥50 points** (all model-missed "lake" points included), because the current
   labels are AI-only. Relabel the 84 "unsure" points. Report results with unsure excluded / as lake / as not lake.
3. **Calibration first (zero training):** fit one threshold/temperature on a validation split carved from the
   *train* blocks (3 of 18). Then test on both test sets.
4. **Fine-tune (only after 1–3):** decoder-only (encoder frozen, ~11.9 M params), Adam 1e-5, crops 256, batch 2–4,
   float16 caches. Mix in DLR's own training tiles (Zenodo 15723721 train/, CC-BY) as replay, plus point-masked BCE
   on our labels. Use the teacher term only near labelled points. 3 seeds, early stop on the train-block validation
   split, and report mean ± sd. Each run is about 10–60 min CPU, run one at a time to stay within memory.
5. **Distillation** (the internal reviewer's smallunet.py) is optional. It can be claimed only "equal and faster" unless held-out
   data show better.
Needs from the owner/team: OK to spend ~1–2 days of CPU time on labelling and short runs; a human for the 50-point spot
check; which two extra shelves matter most.

## Reproduce Step 1

```
cd <repo root>
bash scripts/fetch_sources.sh
envs/venv/bin/python scripts/run_testset.py --run runs/<date>_baseline_testset \
    --local-safe Enderby-1-1=<L2A.SAFE> Enderby-1-2=<L2A.SAFE> Enderby-1-3=<L2A.SAFE>
envs/venv/bin/python scripts/score_run.py runs/<date>_baseline_testset
envs/venv/bin/python -m pytest -q tests
```
Enderby L2A: `python3 data/l1c/fetch_gcs_safe.py tiles/39/D/VF/S2A_MSIL1C_20170104T054712_N0204_R019_T39DVF_20170104T054707.SAFE/`
(717 MB, md5-checked), create the empty `DATASTRIP/*/QI_DATA` and `GRANULE/*/AUX_DATA` folders, then
`data/sen2cor/Sen2Cor-02.08.00-Linux64/bin/L2A_Process --resolution 10 --output_dir data/l2a_local <SAFE>`
(Sen2Cor 2.8.0 installer: step.esa.int/thirdparties/sen2cor/2.8.0/, sha256 0b61f903…b21e; default GIPP, no DEM; ~16 min).
DLR's own Sen2Cor version/settings are not stated (their product is dated 2019-12-02, consistent with 2.8).
