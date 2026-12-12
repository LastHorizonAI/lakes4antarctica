"""Round-4 data step A2: partial read of Tuckett et al. 2025 (Zenodo 14865075, CC-BY-4.0): annual recurrence frequency + annual max-extent 30 m rasters 2013/14-2020/21.
Uses HTTP range reads of the 7.8 GB zip (system python3 + remotezip). Skips existing files. Output data/tuckett/."""
import os, sys
from remotezip import RemoteZip
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tuckett"); os.makedirs(OUT, exist_ok=True)
u = "https://zenodo.org/api/records/14865075/files/Antarctic_wide_surface_meltwater_data.zip/content"
want = ["Annual_recurrence_frequency_geotiff/ANT_WIDE_Annual_Reccurence_Freq.tif"] + [f"Annual_AntWide_30m_geotiffs/ANT_WIDE_{y}_{y+1}_30m_raster.tif" for y in range(2013, 2021)]
z = RemoteZip(u)
for w in want:
    dst = os.path.join(OUT, os.path.basename(w))
    if os.path.exists(dst) and os.path.getsize(dst) > 0: continue
    z.extract(w, OUT + "/_tmp"); os.replace(os.path.join(OUT, "_tmp", w), dst); print("got", dst, os.path.getsize(dst) // 10**6, "MB", flush=True)
print("done")
