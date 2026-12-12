# Licensing of this repository

**Approved by the owner on 2026-12-11.** This file replaces the earlier licence recommendation. Nothing has been published yet.

| Material | Licence | Where |
|---|---|---|
| Our code: `src/`, `scripts/`, `tests/`, `Makefile`, `data/l1c/fetch_gcs_safe.py`, `notes/offset_check.py` | **MIT**, Copyright (c) 2026 Cristian Andrade, Last Horizon | `LICENSE` |
| Our own derived data and figures: `labels/`, `runs/`, `maps/` (our outputs, metadata, quick-looks, checksums), `results/`, `figures/`, the spot-check and labelling material (`spotcheck/`, `labeling/`, when included) | **CC BY 4.0**, credit "Cristian Andrade, Last Horizon" | `LICENSE-DATA` |
| Third-party material | its own licence, not relicensed | `THIRD_PARTY_NOTICES.md` |

## Not covered by CC BY 4.0

- DLR code (MIT), DLR weights, labels, test masks and AOI shapefiles (CC BY 4.0 from DLR): `data/aoi/`, `data/aoi_Baudouin/`, `data/aoi_Riiser/`, `data/polarlakes_ref/`, and the downloaded `data/labels/` and `data/weights/` (git-ignored).
- Chudley et al. code (CC BY 4.0): `upstream/chudley/`.
- TerraMind-1.0-tiny (Apache-2.0), downloaded at run time; the small trained heads in `runs/2026-12-09_TerraMind_tiny_head/` are ours.
- Sentinel-2 imagery and derived rasters (Copernicus free, full and open), not redistributed.
- Supplement tables of the DLR paper in `data/paper/`: licence unverified; excluded from the public export.

Text files such as the README and notes describe the work; where they quote third-party material, that material keeps its licence.
