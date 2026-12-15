"""Buoys of the Balearic case (notebook 03). Case-only.

- Puertos del Estado deep-water buoys Dragonera, Capdepera and Mahón: GLOBES 1
  (:data:`GLOBES_FILES`, read with :func:`bluemath_tk.waves.globes.read_globes`;
  global buoy database, on the GeoOcean cluster in
  ``/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL``, one text file per station
  with a ``#`` header). The same Puertos del Estado data as PORTUS (checked hour by
  hour against the PORTUS exports: Hs, Tp, Tm02 and the spreading identical, the mean
  direction in 97 % of hours), with the buoy depth, records to 2026-08 and a
  timestamp flag (``FL2`` = 1: keep). Use: non-commercial, cite GLOBES and Puertos
  del Estado; redistributing the data needs Puertos del Estado's permission (the
  portal publishes metrics and figures only).
- SOCIB Cala Millor AWAC 600 kHz on a fixed benthic node (~18 m), hourly 2011-2025:
  "Wave parameters (in situ)" v1.0.0, https://doi.org/10.5281/zenodo.17988245
  (CC BY 4.0), file ``clm_waves_final.nc``.

What each record gives, in HyWaves names:

- ``hs``: significant wave height (spectral Hm0 for the AWAC);
- ``tp``: peak period;
- ``dir``: mean direction, coming from (the reconstruction's ``dir`` is the mean
  direction ``dm`` of the summed spectrum);
- no ``spr``: GLOBES ``Sp`` is the spreading at the spectral peak (it equals the
  PORTUS peak column), narrower than the whole-band spreading of the
  reconstruction; it is kept as ``spr_peak`` (not ``dspr``, which the loader would
  take as ``spr``). The AWAC gives no spreading;
- no ``tm01`` (the buoys give Tm02 or zero-crossing periods) and no spectra.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

GLOBES_DIR = Path("/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL")
GLOBES_FILES = {
    "Dragonera": "dragonera-2820-esp-pde",
    "Capdepera": "capdepera-1814-esp-pde",
    "Mahon": "mahon-2838-esp-pde",
}
SOCIB_DOI = "https://doi.org/10.5281/zenodo.17988245"
SOCIB_GOOD_QC = (1, 2)

ATTRS = {
    "hs": {"long_name": "Significant wave height", "units": "m"},
    "tp": {"long_name": "Peak wave period", "units": "s"},
    "dir": {"long_name": "Mean wave direction (coming from)", "units": "degree"},
}


def _record(data: dict[str, np.ndarray], time: pd.DatetimeIndex, attrs: dict) -> xr.Dataset:
    out = xr.Dataset(
        {name: ("time", np.asarray(values, dtype="float32")) for name, values in data.items()},
        coords={"time": time.values.astype("datetime64[ns]")},
        attrs=attrs,
    )
    for name in out.data_vars:
        out[name].attrs = ATTRS[name]
    out = out.sortby("time")
    return out.isel(time=~out.indexes["time"].duplicated())


def read_socib_awac(path: str | Path) -> xr.Dataset:
    """
    The SOCIB Cala Millor AWAC record (``clm_waves_final.nc``) as a processed hourly record.

    Only values with QC flag 1 or 2 (good, probably good) are kept for ``hs`` and
    ``dir`` (``VHM0_QC``, ``VMDR_QC``); ``tp`` (``VTPK``) has no flag and follows ``hs``.
    The instrument error code (``ECOD``, non-zero in ~2 % of hours, undocumented in
    the file) is not used.

    Returns
    -------
    xarray.Dataset
        ``hs``, ``tp``, ``dir`` on ``time``; attrs ``lon``, ``lat``, ``source``.
    """
    with xr.open_dataset(path) as ds:
        ds = ds.squeeze(drop=True)
        good_hs = ds["VHM0_QC"].isin(SOCIB_GOOD_QC).values
        good_dir = ds["VMDR_QC"].isin(SOCIB_GOOD_QC).values
        data = {
            "hs": np.where(good_hs, ds["VHM0"].values, np.nan),
            "tp": np.where(good_hs, ds["VTPK"].values, np.nan),
            "dir": np.where(good_dir, ds["VMDR"].values, np.nan),
        }
        attrs = {
            "source": f"SOCIB Cala Millor AWAC 600 kHz, {SOCIB_DOI}",
            "lon": float(ds.attrs["geospatial_lon_min"]),
            "lat": float(ds.attrs["geospatial_lat_min"]),
        }
        time = pd.DatetimeIndex(ds["TIME"].values)
    return _record(data, time, attrs)


SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def offshore_sector(direction: xr.DataArray) -> xr.DataArray:
    """Eight 45° sectors (``N`` = 337.5-22.5°) of a nautical coming-from direction."""
    index = np.floor(((direction.values + 22.5) % 360) / 45)
    labels = np.array(SECTORS + ("",), dtype=object)[np.where(np.isfinite(index), index, 8).astype(int)]
    return xr.DataArray(labels, coords=direction.coords, dims=direction.dims, name="sector")


def hs_by_offshore_sector(
    buoy: xr.Dataset,
    estimates: dict[str, xr.Dataset],
    site: str,
    offshore_dir: xr.DataArray,
) -> pd.DataFrame:
    """
    Hs of each estimate against one buoy, per sector of the offshore direction.

    Only hours with the buoy, every estimate and the offshore direction are kept, so
    the estimates share their hours in each sector.

    Parameters
    ----------
    buoy
        Buoy records on ``(time, sites)``.
    estimates
        Label -> dataset on ``(time, sites)`` with ``hs`` at ``site``.
    site
        Buoy site.
    offshore_dir
        Offshore mean direction on ``time`` (the goal that sets the sector).

    Returns
    -------
    pandas.DataFrame
        One row per sector and estimate: ``share`` (of the hours), ``n``, ``buoy_mean``,
        ``estimate_mean``, ``bias``, ``rmse`` (estimate - buoy, m).
    """
    from bluemath_tk.core import metrics

    obs = buoy["hs"].sel(sites=site).to_series().rename("buoy")
    columns = [obs] + [ds["hs"].sel(sites=site).to_series().rename(label) for label, ds in estimates.items()]
    columns.append(offshore_sector(offshore_dir).to_series().rename("sector"))
    table = pd.concat(columns, axis=1, join="inner").dropna()
    table = table[table["sector"] != ""]
    rows = []
    for sector, hours in table.groupby("sector"):
        for label in estimates:
            rows.append({
                "sector": sector, "estimate": label, "share": len(hours) / len(table), "n": len(hours),
                "buoy_mean": hours["buoy"].mean(), "estimate_mean": hours[label].mean(),
                "bias": metrics.bias(hours["buoy"], hours[label]),
                "rmse": metrics.rmse(hours["buoy"], hours[label]),
            })
    out = pd.DataFrame(rows)
    out["sector"] = pd.Categorical(out["sector"], categories=SECTORS, ordered=True)
    return out.sort_values(["sector", "estimate"]).reset_index(drop=True)
