"""Buoys of the DeltaEbro case (notebook 03). Case-only.

- Puertos del Estado Tarragona (deep, 688 m, 2004-2026) and Costera de Tarragona
  (15 m, 1992-2026): GLOBES 1 (:data:`GLOBES_FILES`, read with
  :func:`bluemath_tk.waves.globes.read_globes`; the same data as PORTUS, hourly,
  ``FL2`` = 1 kept). Use: non-commercial, cite GLOBES and Puertos del Estado; not
  redistributed (the portal publishes metrics and figures only).
- ICATMAR buoys Cap de Tortosa (66 m) and Tarragona (70 m), SeaView SVS-603HR
  wave sensors, every 20 min, CC BY 4.0 ("ICATMAR (year), Boia ..., icatmar.cat"):
  the public ERDDAP of ICM-CSIC (:data:`ICATMAR_ERDDAP`). Near-real-time data
  without QC flags: :func:`read_icatmar` drops the sentinels (65.535) and values
  out of range, and averages to hourly. Records start 2025-12-26 (Tarragona) and
  2026-11-29 (Cap de Tortosa). Columns checked against the Puertos del Estado buoys
  (ICATMAR Tarragona, 2025-12 to 2026-08, ~5,800 hours): ``VHM0_WAVE`` against
  Costera de Tarragona r = 0.95; ``VMDR_WAVE`` median |difference| 9°; the period is
  ``VGTPK_WAVE`` (median 4.8 s, p99 9.8 s against 5.0 and 11.0 s): ``VTPK_WAVE``,
  labelled the spectral peak, has a median of 2.8 s, and ``VMH1_WAVE``, labelled
  Tm01 in s, holds values like a height (labels of the ERDDAP do not match).

What each record gives, in HyWaves names: ``hs`` (Hm0), ``tp`` (peak period),
``dir`` (mean direction, coming from). No ``spr`` (Puertos del Estado's ``Sp`` is
at the spectral peak, kept as ``spr_peak``; ICATMAR gives bulk a1, b1 whose
definition is not documented), no ``tm01``, no spectra.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger("hywaves.deltaebro_buoys")

GLOBES_DIR = Path("/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL")
GLOBES_FILES = {
    "Tarragona": "tarragona-2720-esp-pde",
    "CosteraTarragona": "costera-de-tarragona-1712-esp-pde",
}
ICATMAR_ERDDAP = "https://hebe.icm.csic.es/erddap/tabledap"
ICATMAR_DATASETS = {
    "ICATMAR_CapTortosa": "BUOY_TORT_WAVE",
    "ICATMAR_Tarragona": "BUOY_TARR_WAVE",
}
ICATMAR_COLUMNS = {"VHM0_WAVE": "hs", "VGTPK_WAVE": "tp", "VMDR_WAVE": "dir"}
VALID = {"hs": (0.0, 15.0), "tp": (1.0, 30.0), "dir": (0.0, 360.0)}

ATTRS = {
    "hs": {"long_name": "Significant wave height (Hm0)", "units": "m"},
    "tp": {"long_name": "Peak wave period", "units": "s"},
    "dir": {"long_name": "Mean wave direction (coming from)", "units": "degree"},
}


def download_icatmar(instrument_id: str, folder: Path) -> Path:
    """
    Download (again) the whole record of an ICATMAR wave buoy as CSV.

    Parameters
    ----------
    instrument_id : str
        A key of :data:`ICATMAR_DATASETS`.
    folder : Path
        Where the raw CSV is kept (``<dataset>.csv``).

    Returns
    -------
    Path
        The CSV file.
    """
    dataset = ICATMAR_DATASETS[instrument_id]
    query = ",".join(["time", "latitude", "longitude", *ICATMAR_COLUMNS])
    raw = pd.read_csv(f"{ICATMAR_ERDDAP}/{dataset}.csv?{query}", skiprows=[1])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset}.csv"
    raw.to_csv(path, index=False)
    logger.info("%s: %d records to %s", dataset, len(raw), path)
    return path


def read_icatmar(path: Path) -> xr.Dataset:
    """
    An ICATMAR wave buoy CSV (:func:`download_icatmar`) as an hourly record.

    Values out of :data:`VALID` (the 65.535 sentinel included) are dropped; an hour
    takes the samples within 30 min of it: median ``hs`` and ``tp``, circular mean
    ``dir`` (an hour needs ``hs``).

    Returns
    -------
    xarray.Dataset
        ``hs``, ``tp``, ``dir`` on hourly ``time`` (UTC); attrs ``source``,
        ``lon``, ``lat``.
    """
    raw = pd.read_csv(path, parse_dates=["time"]).rename(columns=ICATMAR_COLUMNS)
    for name, (low, high) in VALID.items():
        bad = ~raw[name].between(low, high) | ((name == "hs") & (raw[name] <= 0))
        raw.loc[bad, name] = np.nan
    raw["hour"] = raw["time"].dt.tz_localize(None).dt.round("h")
    theta = np.radians(raw["dir"])
    raw["u"], raw["v"] = np.sin(theta), np.cos(theta)
    hourly = raw.groupby("hour")
    out = pd.DataFrame(
        {
            "hs": hourly["hs"].median(),
            "tp": hourly["tp"].median(),
            "dir": np.degrees(np.arctan2(hourly["u"].mean(), hourly["v"].mean())) % 360,
        }
    ).dropna(subset=["hs"])
    ds = xr.Dataset(
        {name: ("time", out[name].to_numpy(dtype="float32")) for name in ATTRS},
        coords={"time": out.index.to_numpy().astype("datetime64[ns]")},
        attrs={
            "source": f"ICATMAR {Path(path).stem}, {ICATMAR_ERDDAP} (CC BY 4.0), hourly from 20 min",
            "lon": float(raw["longitude"].median()),
            "lat": float(raw["latitude"].median()),
        },
    )
    for name in ds.data_vars:
        ds[name].attrs = ATTRS[name]
    return ds
