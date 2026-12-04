"""USGS wave ADCPs off north Tutuila, Feb-Jul 2015 (notebook 03). Case-only.

Rosenberger and Storlazzi (2017), *Time-series oceanographic data from the National
Park of American Samoa, Tutuila, American Samoa, 2015*, USGS data release,
https://doi.org/10.5066/F7RN362H (public domain). Moorings AMS15M1, M2, M4 and M5
carry an RDI Workhorse ADCP at 18-20 m with burst wave statistics every 2 h
(``*T01adc-wvs-p.nc``, EPIC format; M3 has none). Download the zips from the
release into ``inputs/Observations/raw/usgs_2015/`` and keep the ``*-wvs-p.nc`` files.

The files give Hs, the peak period and the **peak** direction (coming from), no
spreading and no spectrum: :func:`read_wvs` fills ``hs`` and ``tp``, keeps the peak
direction as ``dp`` and leaves ``tm01``, ``dir`` (a mean direction in the CDIP
records) and ``spr`` NaN, so they are not compared with the wrong quantity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

#: Release DOI, written into the processed files.
DOI = "https://doi.org/10.5066/F7RN362H"
#: EPIC ``time`` is the true Julian day: 2440000 = 1968-05-23 00:00 UTC.
_EPIC_ORIGIN = (2440000, pd.Timestamp("1968-05-23"))


def epic_times(ds: xr.Dataset) -> pd.DatetimeIndex:
    """UTC times of an EPIC file: Julian day ``time`` plus ``time2`` milliseconds."""
    day, origin = _EPIC_ORIGIN
    days = pd.to_timedelta(ds["time"].values.astype("int64") - day, unit="D")
    return pd.DatetimeIndex(origin + days + pd.to_timedelta(ds["time2"].values, unit="ms"))


def read_wvs(path: str | Path) -> xr.Dataset:
    """
    One ``*-wvs-p.nc`` file as a processed buoy record on ``time`` (rounded to the hour).

    Returns
    -------
    xarray.Dataset
        ``hs`` (m), ``tp`` (s, peak), ``dp`` (deg, peak, coming from), and ``tm01``,
        ``dir``, ``spr`` all NaN; attrs ``lon``, ``lat``, ``water_depth``, ``source``.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        time = epic_times(ds).round("h")

        def series(name: str) -> np.ndarray:
            values = ds[name].values.reshape(len(time)).astype("float32")
            return np.where(np.abs(values) < 1e30, values, np.nan)

        nan = np.full(len(time), np.nan, dtype="float32")
        out = xr.Dataset(
            {"hs": ("time", series("wh_4061")), "tp": ("time", series("wp_peak")),
             "tm01": ("time", nan), "dir": ("time", nan), "spr": ("time", nan),
             "dp": ("time", series("wvdir"))},
            coords={"time": time.values.astype("datetime64[ns]")},
            attrs={"source": f"USGS wave ADCP (RDI wave statistics), {DOI}", "station": Path(path).name,
                   "lon": float(ds.attrs["longitude"]), "lat": float(ds.attrs["latitude"]),
                   "water_depth": float(ds.attrs["WATER_DEPTH"])},
        )
    out["hs"].attrs = {"long_name": "Significant wave height", "units": "m"}
    out["tp"].attrs = {"long_name": "Peak wave period", "units": "s"}
    out["dp"].attrs = {"long_name": "Peak wave direction (coming from)", "units": "degree"}
    out = out.sortby("time")
    return out.isel(time=~out.indexes["time"].duplicated())
