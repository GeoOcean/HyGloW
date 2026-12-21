"""NOWPHAS gauges of the Okinawa case (notebook 03). Case-only.

Naha Port (702) and Nakagusuku Bay Port (701): seabed ultrasonic Doppler wave
directional meters (DWDM) of NOWPHAS (MLIT, processed by PARI), 1973-2024, from
GLOBES 1 (``/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL``; times in UTC,
2-hourly; Government of Japan Standard Terms of Use 2.0: reuse and
redistribution with attribution, cite GLOBES and NOWPHAS).

What each record gives, in HyWaves names:

- ``hs``: H1/3, the zero-crossing significant height (not the spectral Hm0;
  about 5 % lower in deep water, closer in shallow water);
- ``t13``: T1/3, the period of the highest third (GLOBES ``Tz`` column): neither
  Tp nor Tm01, so it is kept for reference and not compared;
- ``dir_main``: NOWPHAS main wave direction (coming from), present in about half
  of the records: not the mean direction of the reconstruction, not compared;
- no Tp, no Tm, no spreading, no spectra.

Cleaning on top of ``FL2`` = 1: isolated spikes (Hs above twice both neighbours
and 1 m more) and runs of 6 or more identical Hs values (12 h stuck) are dropped
(``tmp/data_check/gauges_check.py``: one spike per gauge, 12 stuck records at
Nakagusuku).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from bluemath_tk.waves.globes import GLOBES_NULL, globes_header

GLOBES_DIR = Path("/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL")
GLOBES_FILES = {
    "Naha": "naha-port-702-jpn-nowphas",
    "Nakagusuku": "nakagusuku-bay-port-701-jpn-nowphas",
}
COLUMNS = ["date", "time", "hs", "hmax", "tp", "t13", "tm", "dir_main", "sp", "fl1", "fl2"]
ATTRS = {
    "hs": {"long_name": "Significant wave height H1/3 (zero-crossing)", "units": "m"},
    "t13": {"long_name": "Significant wave period T1/3 (zero-crossing)", "units": "s"},
    "dir_main": {"long_name": "NOWPHAS main wave direction (coming from)", "units": "degree"},
}
STUCK_RECORDS = 6


def clean_mask(hs: pd.Series) -> pd.Series:
    """True where an Hs record is kept: no isolated spike, not in a stuck run."""
    neighbours = pd.concat([hs.shift(1), hs.shift(-1)], axis=1).max(axis=1)
    spike = (hs > 2 * neighbours) & (hs - neighbours > 1.0)
    run = (hs.diff() != 0).cumsum()
    stuck = hs.groupby(run).transform("size") >= STUCK_RECORDS
    return ~(spike | stuck)


def read_nowphas(name: str) -> xr.Dataset:
    """One gauge as ``hs``, ``t13``, ``dir_main`` on ``time`` (UTC), cleaned."""
    path = GLOBES_DIR / GLOBES_FILES[name]
    header = globes_header(path)
    raw = pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=COLUMNS, na_values=[GLOBES_NULL])
    raw = raw[(raw["fl2"] == 1) & raw["hs"].notna()]
    raw.index = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y/%m/%d %H:%M:%S")
    raw = raw[~raw.index.duplicated()].sort_index()
    keep = clean_mask(raw["hs"])
    raw = raw[keep]
    out = xr.Dataset(
        {v: ("time", raw[v].to_numpy(dtype="float32")) for v in ATTRS},
        coords={"time": raw.index.to_numpy().astype("datetime64[ns]")},
        attrs={
            "source": f"GLOBES 1, {path.name} (NOWPHAS, MLIT / PARI)",
            "buoy_depth": float(header["BUOY DEPTH"]),
            "usage": header.get("USAGE", ""),
            "dropped_by_cleaning": int((~keep).sum()),
        },
    )
    for v in out.data_vars:
        out[v].attrs = ATTRS[v]
    return out


def lag_check(record: xr.Dataset, offshore: xr.DataArray, max_lag_h: int = 12) -> int:
    """Lag (h) of the best Hs correlation with an offshore series: 0 = times agree."""
    g = record["hs"].to_series()
    w = offshore.to_series()
    corr = {lag: g.corr(w.shift(lag).reindex(g.index)) for lag in range(-max_lag_h, max_lag_h + 1)}
    return int(max(corr, key=lambda k: np.nan_to_num(corr[k], nan=-1)))
