"""Shelf definitions for mapping. Each shelf: DLR PolarLakes AOI polygon (optionally clipped to a box), a
reference raster whose 10 m EPSG:3031 grid we snap to (so outputs overlay PolarLakes), and an output folder."""
import os
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from shapely.geometry import box
from . import ROOT

D = os.path.join(ROOT, "data")
SHELVES = {
    "Nivlisen": dict(aoi=f"{D}/aoi/AOI_Nivlisen.shp", ref=f"{D}/polarlakes_ref/bw_2024-01-16.tif", clip=None,
                     out=os.path.join(ROOT, "maps"), full_ref_grid=True),
    "Riiser": dict(aoi=f"{D}/aoi_Riiser/AOI_Riiser.shp", ref=f"{D}/aoi_Riiser/sum_2023-11-01_2024-03-31_Riiser.tif",
                   clip=None, out=os.path.join(ROOT, "maps", "Riiser")),
    # Roi Baudouin AOI is 8,430 km2; we map two lake-rich parts (together 90% of PolarLakes 2023/24 lake pixels).
    "Baudouin-W": dict(aoi=f"{D}/aoi_Baudouin/AOI_Baudouin.shp",
                       ref=f"{D}/aoi_Baudouin/sum_2023-11-01_2024-03-31_Baudouin.tif",
                       clip=(980000, 1855000, 1035000, 1890000), out=os.path.join(ROOT, "maps", "Baudouin-W")),
    "Baudouin-E": dict(aoi=f"{D}/aoi_Baudouin/AOI_Baudouin.shp",
                       ref=f"{D}/aoi_Baudouin/sum_2023-11-01_2024-03-31_Baudouin.tif",
                       clip=(1150000, 1844000, 1210000, 1885000), out=os.path.join(ROOT, "maps", "Baudouin-E")),
}


def aoi_geom(shelf):
    c = SHELVES[shelf]
    g = gpd.read_file(c["aoi"]).to_crs(3031)
    geom = g.union_all()
    if c["clip"]:
        geom = geom.intersection(box(*c["clip"]))
    return geom


def grid(shelf):
    """Returns (transform, shape, crs, aoi_mask, aoi_bounds) on the shelf's 10 m PolarLakes-aligned grid."""
    c = SHELVES[shelf]
    geom = aoi_geom(shelf)
    with rasterio.open(c["ref"]) as d:
        tr, shape, crs = d.transform, d.shape, d.crs
        if not c.get("full_ref_grid"):
            w = from_bounds(*geom.bounds, transform=tr)
            c0, r0 = int(np.floor(w.col_off)) - 1, int(np.floor(w.row_off)) - 1
            w = rasterio.windows.Window(c0, r0, int(np.ceil(w.width)) + 3, int(np.ceil(w.height)) + 3)
            tr = rasterio.windows.transform(w, tr); shape = (int(w.height), int(w.width))
    aoi = rasterize([(geom, 1)], out_shape=shape, transform=tr, fill=0, dtype="uint8") == 1
    return tr, shape, crs, aoi, geom.bounds
