
## 2026-11-28 round 2
- `data/weights/chudley/crevasse-hydrology-unet.keras` md5 337aef456c0ada07468c9809fe2c38c2 (github.com/trchudley/crevasse-hydrology-unet @ b11df8c, CC-BY-4.0)

## Round 3
- `data/polarlakes_r3/` (PolarLakes bi-weekly masks + contribution maps, Baudouin/Nivlisen/Riiser, 2022-11..2024-03): 120 files, md5-of-md5s `f3773818a6be77ba9567560ad17a6afb`; rebuild with `scripts/fetch_polarlakes_r3.sh`.
- Sentinel-1 per-point features: `runs/2026-11-28_r3/s1_points.jsonl` (rebuildable with `scripts/r3_s1.py`).
data/melt/melting-1979-2025-v1.zip md5 4342dbae977621eb24be4f64bd4728a8 (Picard 2025, https://snow.univ-grenoble-alpes.fr/melting/; rebuildable)
data/tuckett/*.tif (Zenodo 14865075 partial; md5): 2013_14 0165e9a4382736c337706fa5f1ce1dc2, 2014_15 65f2e5d098ed60c7af6b01b49a57403f, 2015_16 d5cd523f0e05bc30e6695665e69c24de, 2016_17 e6eec61476600f34de823bdff8846c62, 2017_18 60bc8cc551ac0aa649dcc4d183e5f76a, 2018_19 0cccb81b68dae3aacab01b6c2909dd54, 2019_20 fc70d411fdf3234562761532a8e385af, 2020_21 312de47c15be8fd46c991b86be46a178, recurrence 7bf74bbbdae90eafec56014ee1d293a0 (rebuildable: scripts/fetch_tuckett.py)
data/rema/*.tif: 12 REMA v2.0 10 m tiles (rebuildable: scripts/fetch_rema.sh); data/polarlakes_r3/: 454 tif (rebuildable: scripts/fetch_polarlakes_all.sh)
