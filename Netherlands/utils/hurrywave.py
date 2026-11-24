"""HurryWave ERA5 hindcast at buoy stations (Paulina, 2026-11, preliminary) -> one Zarr.

Case-specific (not in the template). ``inputs/HurryWave/raw/hw_runs_era5_all_his.zip``
holds 80 yearly HurryWave v2.3.2 runs (``<YYYY>1229_0000__<YYYY+1>1231_2359``,
1946-2025), all with the setup ``stat_excltriads_fromstress``: stationary, triads
excluded, wind input from the ERA5 stress (read from the name). Each run starts on
29 December of the year before; those days are spin-up and are dropped. Output is
hourly bulk at 292 points (``station_001`` ...) on the NW European shelf, many at
buoys; the water depth is constant in time (no tide or surge).

- :func:`build_store` — ``inputs/HurryWave/hurrywave_era5.zarr``: ``hs``, ``tp``,
  ``dir`` (peak direction, nautical, coming-from), ``spr``, ``wind_speed``,
  ``wind_dir`` on ``(time, station)``, with ``lon``, ``lat``, ``depth``, the matched
  case buoy (``buoy``, ``buoy_distance_m``) and ``paulina.csv`` location
  (``location``, ``location_distance_m``) per station; chunks of one station.
- :func:`open_store`, :func:`buoy_stations` — the store, and the station of each
  case buoy (nearest within :data:`MATCH_DISTANCE_M`).
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from utils.config import ONSHORE_WAVES, resolve

logger = logging.getLogger("hywaves.hurrywave")

HURRYWAVE_DIR = "inputs/HurryWave"
ZIP_FILE = f"{HURRYWAVE_DIR}/raw/hw_runs_era5_all_his.zip"
STORE = f"{HURRYWAVE_DIR}/hurrywave_era5.zarr"
CATALOG_FILE = "inputs/Observations/raw/paulina/paulina.csv"
RUN = "stat_excltriads_fromstress"
MATCH_DISTANCE_M = 1000.0

#: HurryWave his variable -> store variable.
VARIABLES = {
    "point_hm0": "hs",
    "point_tp": "tp",
    "point_wavdir": "dir",
    "point_dirspr": "spr",
    "wind_speed": "wind_speed",
    "wind_direction": "wind_dir",
}
_MEMBER = re.compile(rf"hw_runs_era5_all/(\d{{8}})_0000__(\d{{4}})1231_2359/runs/{RUN}/hurrywave_his\.nc$")
_M_PER_DEG = 111_195.0


def _distances_m(lon: np.ndarray, lat: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    """Equirectangular distances (m), ``(len(lon), len(lon2))``."""
    dx = (lon2[None, :] - lon[:, None]) * np.cos(np.deg2rad(lat[:, None])) * _M_PER_DEG
    dy = (lat2[None, :] - lat[:, None]) * _M_PER_DEG
    return np.hypot(dx, dy)


def _case_buoys() -> pd.DataFrame:
    """``id, lon, lat`` of the case observations."""
    features = json.loads(resolve(ONSHORE_WAVES).read_text())["features"]
    return pd.DataFrame(
        [
            {"id": f["properties"]["instrument_id"], "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1]}
            for f in features
        ]
    )


def _nearest(lon: np.ndarray, lat: np.ndarray, ids: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per station, the nearest of *ids* within :data:`MATCH_DISTANCE_M` (else ``""``) and its distance."""
    d = _distances_m(lon, lat, lon2, lat2)
    j = d.argmin(axis=1)
    dist = d[np.arange(len(lon)), j]
    return np.where(dist <= MATCH_DISTANCE_M, ids[j], ""), dist


def _members(archive: zipfile.ZipFile) -> list[tuple[str, int]]:
    """Yearly members of :data:`RUN` and their year, in time order."""
    found = [(m.group(0), int(m.group(2))) for n in archive.namelist() if (m := _MEMBER.search(n))]
    return sorted(found, key=lambda x: x[1])


def _stations(ds: xr.Dataset) -> xr.Dataset:
    """Station coordinates and buoy matches from one his file."""
    lon = ds.station_x.values.astype(float)
    lat = ds.station_y.values.astype(float)
    depth = ds.point_depth.values
    if np.nanmax(np.nanmax(depth, axis=0) - np.nanmin(depth, axis=0)) > 0:
        raise ValueError("point_depth varies in time: the store assumes no water level")
    buoys = _case_buoys()
    buoy, buoy_d = _nearest(lon, lat, buoys.id.to_numpy(str), buoys.lon.to_numpy(float), buoys.lat.to_numpy(float))
    paulina = pd.read_csv(resolve(CATALOG_FILE))
    loc, loc_d = _nearest(lon, lat, paulina.Location.to_numpy(str), paulina.Lon_degE.to_numpy(float), paulina.Lat_degN.to_numpy(float))
    names = [n.decode().strip() for n in ds.station_name.values]
    return xr.Dataset(
        coords={
            "station": np.arange(1, len(lon) + 1),
            "name": ("station", np.array(names, dtype=object)),
            "lon": ("station", lon),
            "lat": ("station", lat),
            "depth": ("station", np.nanmean(depth, axis=0), {"units": "m", "long_name": "Water depth (constant, no water level)"}),
            "buoy": ("station", buoy.astype(object), {"long_name": f"Case buoy within {MATCH_DISTANCE_M:.0f} m (nearest)"}),
            "buoy_distance_m": ("station", buoy_d),
            "location": ("station", loc.astype(object), {"long_name": f"paulina.csv location within {MATCH_DISTANCE_M:.0f} m (nearest)"}),
            "location_distance_m": ("station", loc_d),
        }
    )


def _read_year(path: Path, year: int, variable: str) -> xr.DataArray:
    """One variable of one yearly run, spin-up days dropped."""
    with xr.open_dataset(path) as ds:
        da = ds[variable].sel(time=slice(f"{year}-01-01", f"{year}-12-31T23:59")).load()
    return da.rename({"stations": "station"}).drop_vars("station", errors="ignore")


def build_store(overwrite: bool = False) -> Path:
    """
    Unpack the yearly runs and write :data:`STORE` (one station per chunk).

    Parameters
    ----------
    overwrite
        Rebuild an existing store.

    Returns
    -------
    Path
        The store.
    """
    store = resolve(STORE)
    if store.exists() and not overwrite:
        logger.info("%s exists", store)
        return store
    with zipfile.ZipFile(resolve(ZIP_FILE)) as archive, tempfile.TemporaryDirectory(dir=resolve(HURRYWAVE_DIR)) as tmp:
        members = _members(archive)
        years = [y for _, y in members]
        if years != list(range(years[0], years[-1] + 1)):
            raise ValueError(f"missing years in {ZIP_FILE}")
        paths = []
        for name, _ in members:
            archive.extract(name, tmp)
            paths.append(Path(tmp) / name)
        logger.info("extracted %d runs (%d-%d)", len(paths), years[0], years[-1])
        with xr.open_dataset(paths[0]) as first:
            stations = _stations(first)
            attrs = {v: dict(first[v].attrs) for v in VARIABLES}
            source_attrs = dict(first.attrs)
        out = stations
        for variable, short in VARIABLES.items():
            da = xr.concat([_read_year(p, y, variable) for p, y in zip(paths, years)], dim="time")
            out[short] = da.assign_coords(station=stations.station).assign_attrs(attrs[variable])
            logger.info("read %s", short)
    time = out.time.to_index()
    if not (time.to_series().diff().dropna() == pd.Timedelta("1h")).all():
        raise ValueError("time axis is not continuous hourly")
    out.attrs = {
        "title": "HurryWave ERA5 hindcast at buoy stations (preliminary)",
        "source": "HurryWave runs by Paulina (delivered 2026-11-24 as hw_runs_era5_all_his.zip)",
        "model": f"{source_attrs.get('Producer', 'HurryWave')} {source_attrs.get('Build-Revision', '').strip('$ ').replace('Rev: ', '')}",
        "run": RUN,
        "run_meaning": "stationary, triads excluded, wind input from ERA5 stress (from the run name)",
        "notes": "spin-up days (29-31 Dec of the previous year) dropped; depth constant in time (no tide or surge); dir is the peak direction",
    }
    encoding = {v: {"chunks": (out.sizes["time"], 1)} for v in VARIABLES.values()}
    out.time.encoding = {}
    encoding["time"] = {"units": f"hours since {time[0]:%Y-%m-%d}", "dtype": "int64"}
    out.to_zarr(store, mode="w", encoding=encoding, consolidated=True)
    logger.info("wrote %s (%d hours x %d stations)", store, out.sizes["time"], out.sizes["station"])
    return store


def open_store() -> xr.Dataset:
    """The HurryWave store (:data:`STORE`)."""
    return xr.open_zarr(resolve(STORE))


def buoy_stations(ds: xr.Dataset | None = None) -> pd.DataFrame:
    """
    The HurryWave station of each case buoy (nearest within :data:`MATCH_DISTANCE_M`).

    Returns
    -------
    pandas.DataFrame
        Indexed by ``buoy``: ``station, distance_m, lon, lat, depth``.
    """
    ds = open_store() if ds is None else ds
    st = ds[["buoy", "buoy_distance_m", "lon", "lat", "depth"]].to_dataframe().reset_index()
    st = st[st.buoy != ""].sort_values("buoy_distance_m").drop_duplicates("buoy")
    return st.rename(columns={"buoy_distance_m": "distance_m"}).set_index("buoy").sort_index()
