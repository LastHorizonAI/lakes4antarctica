# Supraglacial lake maps (DLR released S2 U-Net, p > 0.9, coastline mask) - ALL AREAS PROVISIONAL

**PROVISIONAL**: no human spot check has passed yet (labels so far are AI-only). Do not quote or publish areas. Season 'union' = maximum extent over the few processed dates (2-4 per season), NOT a full-season maximum: a lower bound on the true seasonal maximum extent where dates miss the peak or do not cover the whole AOI.

## Nivlisen

AOI: DLR PolarLakes `AOI_Nivlisen.shp` (2,643.6 km2). Grid: PolarLakes 10 m EPSG:3031 grid. Areas count only pixels with valid Sentinel-2 data inside the AOI. SCL cloud = ESA scene classes 8/9/10 (unreliable over snow; indicative only). 'Union' = maximum extent over the processed dates only.

| Season | Date | S2 items (MGRS tiles) | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |
|---|---|---|---|---|---|---|
| 2023-24 | 2023-12-29 | S2B_32DNG_20231229_0_L2A, S2B_32DNH_20231229_0_L2A, S2B_32DPG_20231229_0_L2A, S2B_32DPH_20231229_0_L2A | 77.8% | 12.9% | 1.02 | 0.00 |
| 2023-24 | 2024-01-12 | S2B_32DNG_20240112_0_L2A, S2B_32DNH_20240112_0_L2A, S2B_32DPG_20240112_0_L2A, S2B_32DPH_20240112_0_L2A, S2B_33DVB_20240112_0_L2A, S2B_33DVC_20240112_0_L2A | 100.0% | 3.1% | 6.58 | 0.00 |
| 2023-24 | 2024-01-22 | S2B_32DNG_20240122_0_L2A, S2B_32DNH_20240122_0_L2A, S2B_32DPG_20240122_0_L2A, S2B_32DPH_20240122_0_L2A, S2B_33DVB_20240122_0_L2A, S2B_33DVC_20240122_0_L2A | 100.0% | 6.2% | 18.93 | 1.71 |
| 2023-24 | 2024-02-27 | S2B_32DNG_20240227_0_L2A, S2B_32DNH_20240227_0_L2A, S2B_32DPG_20240227_0_L2A, S2B_32DPH_20240227_0_L2A, S2B_33DVC_20240227_0_L2A | 79.9% | 4.2% | 19.14 | 0.00 |
| **2023-24** | union of 4 dates | | 100.0% | | **36.26** (max single date 19.14 on 2024-02-27) | |
| 2024-25 | 2024-12-27 | S2B_32DNG_20241227_0_L2A, S2B_32DNH_20241227_0_L2A, S2B_32DPG_20241227_0_L2A, S2B_32DPH_20241227_0_L2A, S2B_33DVB_20241227_0_L2A, S2B_33DVC_20241227_0_L2A | 100.0% | 0.1% | 22.15 | 0.00 |
| 2024-25 | 2025-01-16 | S2B_32DNG_20250116_0_L2A, S2B_32DNH_20250116_0_L2A, S2B_32DPG_20250116_0_L2A, S2B_32DPH_20250116_0_L2A, S2B_33DVB_20250116_0_L2A, S2B_33DVC_20250116_0_L2A | 100.0% | 1.9% | 119.70 | 0.55 |
| 2024-25 | 2025-02-05 | S2B_32DNG_20250205_0_L2A, S2B_32DNH_20250205_0_L2A, S2B_32DPG_20250205_0_L2A, S2B_32DPH_20250205_0_L2A, S2B_33DVB_20250205_0_L2A, S2B_33DVC_20250205_0_L2A | 100.0% | 2.7% | 117.26 | 1.73 |
| 2024-25 | 2025-02-25 | S2B_32DNG_20250225_0_L2A, S2B_32DNH_20250225_0_L2A, S2B_32DPG_20250225_0_L2A, S2B_32DPH_20250225_0_L2A, S2B_33DVB_20250225_0_L2A, S2B_33DVC_20250225_0_L2A | 100.0% | 3.8% | 89.24 | 0.17 |
| **2024-25** | union of 4 dates | | 100.0% | | **191.85** (max single date 119.70 on 2025-01-16) | |
| 2025-26 | 2025-12-12 | S2B_32DNG_20251212_0_L2A, S2B_32DNH_20251212_0_L2A, S2B_32DPG_20251212_0_L2A, S2B_32DPH_20251212_0_L2A, S2B_33DVB_20251212_0_L2A, S2B_33DVC_20251212_0_L2A | 100.0% | 15.1% | 18.92 | 1.05 |
| 2025-26 | 2025-12-28 | S2B_32DNG_20251228_0_L2A, S2B_32DNH_20251228_0_L2A, S2B_32DPG_20251228_0_L2A, S2B_32DPH_20251228_0_L2A | 77.8% | 7.1% | 64.50 | 22.40 |
| 2025-26 | 2026-01-07 | S2B_32DNG_20260107_0_L2A, S2B_32DNH_20260107_0_L2A, S2B_32DPG_20260107_0_L2A, S2B_32DPH_20260107_1_L2A, S2B_33DVC_20260107_1_L2A | 79.1% | 0.4% | 112.13 | 0.12 |
| 2025-26 | 2026-01-17 | S2B_32DNG_20260117_0_L2A, S2B_32DNH_20260117_0_L2A, S2B_32DPG_20260117_0_L2A, S2B_32DPH_20260117_0_L2A, S2B_33DVC_20260117_0_L2A | 79.4% | 24.9% | 63.21 | 5.42 |
| 2025-26 | 2026-01-31 | S2B_32DNG_20260131_0_L2A, S2B_32DNH_20260131_0_L2A, S2B_32DPG_20260131_0_L2A, S2B_32DPH_20260131_0_L2A, S2B_33DVB_20260131_0_L2A, S2B_33DVC_20260131_0_L2A | 100.0% | 67.0% | 123.75 | 85.39 |
| 2025-26 | 2026-02-20 | S2B_32DNG_20260220_0_L2A, S2B_32DNH_20260220_0_L2A, S2B_32DPG_20260220_0_L2A, S2B_32DPH_20260220_0_L2A, S2B_33DVB_20260220_0_L2A, S2B_33DVC_20260220_0_L2A | 100.0% | 58.2% | 8.11 | 0.31 |
| **2025-26** | union of 6 dates | | 100.0% | | **206.45** (max single date 123.75 on 2026-01-31) | |

## 2023/24 overlap check against DLR PolarLakes bi-weekly maximum extent (S1+S2)

| Our date | PolarLakes period file | Ours km2 | PolarLakes km2 (raster, in our valid area) | PolarLakes stats.csv max_area_km2 | IoU | Ours inside PL | PL inside ours |
|---|---|---|---|---|---|---|---|
| 2023-12-29 | bw_2023-12-16.tif | 1.02 | 0.52 | 0.5808 | 0.275 | 0.326 | 0.636 |
| 2024-01-12 | bw_2024-01-01.tif | 6.58 | 6.96 | 9.9878 | 0.578 | 0.754 | 0.712 |
| 2024-01-22 | bw_2024-01-16.tif | 18.93 | 27.34 | None | 0.427 | 0.732 | 0.507 |
| 2024-02-27 | bw_2024-02-16.tif | 19.14 | 17.80 | 17.066899999999997 | 0.692 | 0.789 | 0.848 |

**Nivlisen 2025-26 is a LOWER BOUND** (206.45 km2, 6 dates): no single date gives full clear-sky coverage near the peak - 2025-12-28, 2026-01-07 and 2026-01-17 cover only ~78-79% of the AOI, and 2026-01-31 / 2026-02-20 are full coverage but thin-cloud/haze affected (SCL cloud 67% / 58% of covered area; SCL over-flags snow, quicklook shows haze over the lake chains, 85 of the 124 km2 of 2026-01-31 lake pixels lie under SCL cloud). Other late Jan/Feb 2026 Nivlisen scenes were >90% SCL-cloud and not used.

## Step 3 shelves (2 low-cloud dates per season; PROVISIONAL)

### Riiser-Larsen

| Season | Date | S2 tiles | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |
|---|---|---|---|---|---|---|
| 2023-24 | 2023-12-30 | 6 | 100.0% | 1.0% | 0.81 | 0.01 |
| 2023-24 | 2024-02-11 | 6 | 100.0% | 1.7% | 0.01 | 0.00 |
| **2023-24** | union of 2 dates | | 100.0% | | **0.82** (max single date 0.81 on 2023-12-30) | |
| 2024-25 | 2025-01-26 | 6 | 100.0% | 0.3% | 0.63 | 0.00 |
| 2024-25 | 2025-02-22 | 4 | 100.0% | 2.2% | 0.03 | 0.02 |
| **2024-25** | union of 2 dates | | 100.0% | | **0.66** (max single date 0.63 on 2025-01-26) | |
| 2025-26 | 2025-12-29 | 12 | 100.0% | 4.7% | 0.02 | 0.00 |
| 2025-26 | 2026-01-25 | 6 | 100.0% | 0.3% | 0.06 | 0.00 |
| **2025-26** | union of 2 dates | | 100.0% | | **0.08** (max single date 0.06 on 2026-01-25) | |

### Roi Baudouin W (clip of DLR AOI)

| Season | Date | S2 tiles | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |
|---|---|---|---|---|---|---|
| 2023-24 | 2024-01-14 | 1 | 100.0% | 3.1% | 0.51 | 0.00 |
| 2023-24 | 2024-01-28 | 1 | 89.8% | 0.8% | 2.17 | 0.06 |
| **2023-24** | union of 2 dates | | 100.0% | | **2.43** (max single date 2.17 on 2024-01-28) | |
| 2024-25 | 2025-01-08 | 1 | 100.0% | 2.5% | 5.17 | 0.00 |
| 2024-25 | 2025-02-07 | 1 | 100.0% | 0.0% | 20.11 | 0.36 |
| **2024-25** | union of 2 dates | | 100.0% | | **24.34** (max single date 20.11 on 2025-02-07) | |
| 2025-26 | 2025-12-28 | 1 | 90.4% | 8.7% | 18.08 | 0.16 |
| 2025-26 | 2026-01-23 | 1 | 100.0% | 8.2% | 24.82 | 0.04 |
| **2025-26** | union of 2 dates | | 100.0% | | **33.83** (max single date 24.82 on 2026-01-23) | |

### Roi Baudouin E (clip of DLR AOI)

| Season | Date | S2 tiles | AOI covered | SCL cloud (of covered) | Lake km2 | Lake km2 under SCL cloud |
|---|---|---|---|---|---|---|
| 2023-24 | 2024-01-14 | 2 | 98.4% | 6.4% | 0.05 | 0.00 |
| 2023-24 | 2024-01-28 | 2 | 100.0% | 3.6% | 3.92 | 0.00 |
| **2023-24** | union of 2 dates | | 100.0% | | **3.97** (max single date 3.92 on 2024-01-28) | |
| 2024-25 | 2025-01-12 | 2 | 100.0% | 3.3% | 285.83 | 9.19 |
| 2024-25 | 2025-02-07 | 2 | 98.8% | 1.0% | 360.81 | 2.37 |
| **2024-25** | union of 2 dates | | 100.0% | | **534.50** (max single date 360.81 on 2025-02-07) | |
| 2025-26 | 2026-01-03 | 2 | 98.6% | 5.4% | 272.92 | 0.04 |
| 2025-26 | 2026-02-06 | 2 | 100.0% | 2.0% | 349.81 | 12.64 |
| **2025-26** | union of 2 dates | | 100.0% | | **485.12** (max single date 349.81 on 2026-02-06) | |

