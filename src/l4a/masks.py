"""Post-processing as upstream _apply_masks + sieve: threshold, remove buffered ocean, sieve < 3 px."""
import numpy as np
from rasterio.features import rasterize, sieve
from scipy import ndimage

_coast = None


def coastline(path=None):
    global _coast
    if _coast is None:
        import geopandas as gpd
        from . import COASTLINE
        _coast = gpd.read_file(path or COASTLINE)
        _coast["geometry"] = _coast.geometry.make_valid()   # source polygon has self-intersections
    return _coast


def ocean_buffer(shape, transform, crs, iterations=150, margin=200):
    """True where the (2018 DLR) coastline polygon says ocean, dilated by `iterations` px (8-connected),
    as upstream. The continental polygon is clipped to the scene box in EPSG:3031 *before* reprojection,
    because reprojecting the whole pole-spanning polygon to UTM corrupts it (upstream rasterises it
    without any reprojection, which only works if the scene is already in the shapefile CRS)."""
    from affine import Affine
    from shapely.geometry import box
    import geopandas as gpd
    tr2 = transform * Affine.translation(-margin, -margin)
    H, W = shape[0] + 2 * margin, shape[1] + 2 * margin
    x0, y0 = tr2 * (0, 0)
    x1, y1 = tr2 * (W, H)
    scene = gpd.GeoSeries([box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))], crs=crs)
    c = coastline()
    sb = scene.to_crs(c.crs).buffer(5000).iloc[0]
    clipped = c.clip(sb)
    clipped = clipped[~clipped.is_empty]
    if len(clipped):
        geoms = clipped.to_crs(crs).geometry
        land = rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=tr2, fill=0, dtype="uint8")
    else:
        land = np.zeros((H, W), "uint8")
    oc = land == 0
    if oc.any() and iterations:
        oc = ndimage.binary_dilation(oc, structure=ndimage.generate_binary_structure(2, 2), iterations=iterations)
    return oc[margin:-margin, margin:-margin]


def classify(prob, thr=0.9, exclude=None, sieve_px=3):
    c = (prob > thr).astype("uint8")
    if exclude is not None:
        c[exclude] = 0
    return sieve(c, sieve_px, out=np.zeros(c.shape, np.uint8))
