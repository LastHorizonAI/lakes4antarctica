# Third-party notices

This repository builds on the work of others. Nothing below is relicensed by Last Horizon.

## DLR PolarLakes (MIT) — code basis of `src/l4a/`

`src/l4a/model.py`, `preprocess.py` and `tiling.py` re-implement the inference chain of DLR's PolarLakes workflow
(Zenodo doi:10.5281/zenodo.17467230, commit d7df56b24c8a49e60c62cb0f0274568f35d907e4) so it can read cloud-optimised GeoTIFF windows,
and `model.py` loads DLR's `UNetS2` class from the downloaded upstream code. Treat these files as derived from that MIT-licensed code.
The upstream licence text, reproduced as required:

```
MIT License

Copyright (c) 2025 PolarLakes Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## DLR weights, labels and test masks (CC BY 4.0) — downloaded, not redistributed

- U-Net weights, Zenodo doi:10.5281/zenodo.17467230 (the Zenodo record states CC-BY-4.0). Baumhoer, Köhler, Dirscherl (2025).
- Labels, test masks and annotation rules, Zenodo doi:10.5281/zenodo.15723722, CC-BY-4.0. Baumhoer and Koehler (2025).
- Paper: Koehler, Baumhoer, Wouters, Lhermitte, Dietz (2026), *Environmental Data Science*, doi:10.1017/eds.2026.10065.
- PolarLakes AOI shapefiles (`data/aoi*`, `data/polarlakes_ref/stats.csv`) come from DLR's PolarLakes product, doi:10.15489/uiusp1di1i62, CC BY 4.0.
  Changes by Last Horizon: none to the shapefiles.
- Tables S1 and S3 of the paper's supplement (`data/paper/`): the licence of the supplementary files was **not verified** (the article page did not state it
  in our check). Remove them from a public release unless the licence is confirmed.

## Chudley et al. Greenland crevasse/hydrology U-Net (CC BY 4.0) — `upstream/chudley/`

Code vendored unchanged from github.com/trchudley/crevasse-hydrology-unet at b11df8c; its `LICENSE` (CC BY 4.0) is kept in the folder.
Paper doi:10.1029/2025AV002150, archive doi:10.5281/zenodo.19496372. Used only as a public baseline.

## TerraMind-1.0-tiny (Apache-2.0) — downloaded at run time

IBM / ESA TerraMind via TerraTorch, Hugging Face revision 2b5ac0a. Only small trained heads (`runs/2026-12-09_TerraMind_tiny_head/head_seed*.pt`) are in this repository.

## Imagery

Contains modified Copernicus Sentinel data 2016-2026 (free, full and open access). Landsat imagery, where used, is courtesy of the U.S. Geological Survey.
Sen2Cor 2.8.0 is ESA software used to process Enderby; it is not redistributed.
