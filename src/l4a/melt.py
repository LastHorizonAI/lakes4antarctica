"""Picard (2025) daily passive-microwave melt flags, Antarctica, 25 km, 1979-2025 (data/melt/, free; https://snow.univ-grenoble-alpes.fr/melting/).
melt_days(lon, lat, date, back=21): number of melt days (flag==1) in the `back` days up to and including `date`, in the 3x3 neighbourhood cell with the most melt
(coast cells are masked, so the neighbourhood max is used). Returns None if no valid cell/time (e.g. date after the end of the record)."""
import datetime as dt, os, zipfile
import h5py, numpy as np
from pyproj import Transformer
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_F = os.path.join(ROOT, "data", "melt", "CumJour_Raw-Antarctic-ssmi-1979-2025-H19.nc"); _S = {}
_T = Transformer.from_crs("EPSG:4326", "EPSG:3976", always_xy=True)


def _load():
    if not _S:
        f = h5py.File(_F, "r"); t = f["time"]; u = t.attrs.get("units", b""); u = u.decode() if isinstance(u, bytes) else str(u)
        base = dt.date.fromisoformat(u.split("since")[1].strip()[:10]); unit = u.split()[0].lower()
        mult = {"days": 1, "day": 1, "hours": 1 / 24, "seconds": 1 / 86400}[unit]
        _S.update(f=f, x=f["x"][:], y=f["y"][:], t0=base, days=np.round(t[:] * mult).astype(int), melt=f["rawmelt" if "rawmelt" in f else "melt"])
    return _S


def melt_days(lon, lat, date, back=21):
    S = _load(); x, y = _T.transform(lon, lat); j = int(np.argmin(np.abs(S["x"] - x))); i = int(np.argmin(np.abs(S["y"] - y)))
    d = (dt.date.fromisoformat(str(date)[:10]) - S["t0"]).days; idx = np.nonzero((S["days"] > d - back) & (S["days"] <= d))[0]
    if len(idx) == 0: return None
    blk = S["melt"][idx.min():idx.max() + 1, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
    if (blk >= 0).sum() == 0: return None
    return int((blk == 1).reshape(len(blk), -1).any(1).sum())
