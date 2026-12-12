"""The delivered daily SnapWave run (ShoreShop, 2026-11-15) against HyWaves. Case-only.

``inputs/delivery_2026-11-15/`` holds a SnapWave run on the same mesh, one stationary
run per day 1985-2023 (``snapwave.inp``: wind1 build, ``dtheta`` 9, ``niter`` 40,
``crit`` 0.01, ``gamma`` 0.7), forced at 24 boundary points by daily aggregates of ERA5
(Hs, Tp, mean direction, spreading), water level 0, no wind; output at 2364 points of
the 8 m isobath (``snapwave_NC_his.nc``: Hs, Tp, mean direction, no spreading).

- :func:`boundary_at_goals` gives each goal its nearest delivered boundary point (as the
  2026-11-16 check, ``tmp/dano_check/``), so HyWaves can run on the same forcing
  (``offshore_waves`` entry :data:`OFFSHORE_NAME`, written by :func:`write_goal_zarr`).
- :func:`match_sites` pairs each ``transects`` site with the nearest delivered point;
  :func:`his_on_sites` puts the delivered run on those site ids, so
  :func:`utils.validation.compare` scores it like any reference.
- :func:`daily_reconstruction` turns the hourly reconstruction into daily means, the
  sampling of the delivered forcing; :func:`dynamic_daily` does the same for a dynamic run.
- :func:`era5_at_boundary_points`, :func:`aggregation_match`, :func:`lag_correlation` and
  :func:`collapsed_days` test what the delivered boundary is (13b section 1b).
- :func:`shared_valid` puts several products on the same pairs; :func:`annual_hs`,
  :func:`pooled_metrics`, :func:`plot_buoy_scores` and :func:`headline` feed the summary
  (13d).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.figure import Figure

from utils import metamodel as mm
from utils import simulation as sim
from utils import validation as val
from utils.config import SIMULATIONS, get_offshore_wave, load_goals, resolve
from utils.geometry import site_meta

logger = logging.getLogger("hywaves.delivery")

DELIVERY_DIR = "inputs/delivery_2026-11-15"
#: ``offshore_waves`` entry of the delivered ERA5 boundary at the goals.
OFFSHORE_NAME = "ERA5_delivery"
#: Time origin of the delivered boundary files (``tref`` of ``snapwave.inp``).
TREF = pd.Timestamp("1980-01-01")
#: Delivered boundary files -> HyWaves names.
BOUNDARY_FILES = {"hs": "hs_boundary_*", "tp": "tp_boundary_*", "dir": "dm_boundary_*",
                  "spr": "ERA5_ds", "wl": "ERA5_zs"}
#: Missing values in the delivered boundary files (at or below).
FILL_VALUE = -999.0
#: Delivered point output -> HyWaves names.
HIS_VARS = {"point_hm0": "hs", "point_tp": "tp", "point_wavdir": "dir"}
#: A site and a delivered point farther apart are not paired (km).
MAX_MATCH_KM = 0.25
#: Spreading clipped as the boundary of the training cases (``simulations.bounds.spr``).
MAX_SPREAD = float(SIMULATIONS["bounds"]["spr"][1])
_KM_PER_DEG = 111.195


def _xy_km(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Local flat coordinates (km) around the case latitude."""
    return np.c_[np.asarray(lon) * np.cos(np.radians(35.0)) * _KM_PER_DEG, np.asarray(lat) * _KM_PER_DEG]


def boundary() -> xr.Dataset:
    """
    The delivered boundary forcing on ``(time, point)``: ``hs``, ``tp``, ``dir``, ``spr``, ``wl``.

    Days with a fill value (``-999999`` at 7 points all of January 1997, where the delivered
    run is empty too) are dropped.
    """
    folder = resolve(DELIVERY_DIR)
    points = np.loadtxt(folder / "selected_boundary_points_lonlat.txt")
    out = {}
    for name, pattern in BOUNDARY_FILES.items():
        table = np.loadtxt(next(folder.glob(f"{pattern}.txt")))
        times = TREF + pd.to_timedelta(table[:, 0], "s")
        out[name] = xr.DataArray(table[:, 1:], coords={"time": times, "point": np.arange(len(points))},
                                 dims=("time", "point"))
    out = xr.Dataset(out).assign_coords(lon=("point", points[:, 0]), lat=("point", points[:, 1]))
    filled = (out[["hs", "tp", "dir"]].to_array() <= FILL_VALUE).any(("variable", "point"))
    return out.sel(time=~filled.values)


def nearest_boundary_points() -> pd.Series:
    """The delivered boundary point nearest to each goal (index: goal id as int)."""
    points = boundary()
    xy = _xy_km(points.lon.values, points.lat.values)
    nearest = {}
    for goal, spec in load_goals().items():
        target = _xy_km([spec["target"]["longitude"]], [spec["target"]["latitude"]])
        nearest[int(goal)] = int(np.argmin(np.hypot(*(xy - target).T)))
    return pd.Series(nearest, name="point")


def boundary_at_goals() -> xr.Dataset:
    """
    The delivered forcing at each goal (its nearest boundary point), on ``(goal, time)``.

    ``spr`` is clipped to :data:`MAX_SPREAD` as the training boundaries are.
    """
    points = boundary()
    nearest = nearest_boundary_points()
    out = points.isel(point=xr.DataArray(nearest.to_numpy(), dims="goal")).drop_vars("point")
    out = out.assign_coords(goal=nearest.index.to_numpy())
    out["spr"] = out["spr"].clip(max=MAX_SPREAD)
    out = out.transpose("goal", "time")
    out.attrs = {"hywaves_source": f"{DELIVERY_DIR}: daily ERA5 aggregates at the nearest delivered boundary point",
                 "spr_clipped_to": MAX_SPREAD}
    return out


def write_goal_zarr(overwrite: bool = False) -> Path:
    """Write :func:`boundary_at_goals` to the ``data_path`` of :data:`OFFSHORE_NAME`."""
    path = resolve(get_offshore_wave(OFFSHORE_NAME)["data_path"])
    if path.exists() and not overwrite:
        logger.info("%s exists, kept", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    boundary_at_goals().chunk({"goal": 1, "time": -1}).to_zarr(path, mode="w")
    return path


def open_his() -> xr.Dataset:
    """
    The delivered point output, ``hs``, ``tp``, ``dir`` on ``(time, stations)`` with ``lon``,
    ``lat``. Days where the run is empty (``tp <= 0`` at every point, ``hs`` = 0.001 m: all of
    January 1997) are dropped.
    """
    his = xr.open_dataset(resolve(DELIVERY_DIR) / "snapwave_NC_his.nc")
    out = his[list(HIS_VARS)].rename(HIS_VARS)
    out = out.sel(time=~(out["tp"] <= 0).all("stations").values)
    return out.assign_coords(lon=("stations", his.station_x.values.astype(float)),
                             lat=("stations", his.station_y.values.astype(float)),
                             stations=np.arange(his.sizes["stations"]))


def along_coast_km() -> np.ndarray:
    """Distance (km) of each delivered point along the 8 m line, from Long Bay (their order)."""
    his = open_his()
    xy = _xy_km(his.lon.values, his.lat.values)
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def match_sites(metamodel: str = "transects", max_km: float = MAX_MATCH_KM) -> pd.DataFrame:
    """
    Each site of *metamodel* with its nearest delivered point, closer than *max_km*.

    A delivered point serves one site at most (the nearest), so pairs are independent.

    Returns
    -------
    pandas.DataFrame
        ``site``, ``station``, ``km`` (distance), ``along_km`` (of the delivered point),
        sorted along the coast.
    """
    his = open_his()
    sites = site_meta(mm.set_sites(metamodel))
    site_xy = _xy_km(sites.site_longitude.values, sites.site_latitude.values)
    his_xy = _xy_km(his.lon.values, his.lat.values)
    dist = np.hypot(site_xy[:, None, 0] - his_xy[None, :, 0], site_xy[:, None, 1] - his_xy[None, :, 1])
    station = dist.argmin(axis=1)
    table = pd.DataFrame({"site": sites.sites.values, "station": station,
                          "km": dist[np.arange(len(station)), station]})
    table = table[table["km"] <= max_km].sort_values("km").drop_duplicates("station")
    table["along_km"] = along_coast_km()[table["station"].to_numpy()]
    return table.sort_values("along_km").reset_index(drop=True)


def his_on_sites(matches: pd.DataFrame, period: str | slice | None = None) -> xr.Dataset:
    """The delivered run at the matched stations, on the site ids of *matches* (``(time, sites)``)."""
    his = open_his()
    if period is not None:
        his = his.sel(time=period)
    out = his.isel(stations=matches["station"].to_numpy()).drop_vars(["lon", "lat"])
    out = out.rename(stations="sites").assign_coords(sites=matches["site"].to_numpy()).load()
    return out.assign_coords(site_meta(list(matches["site"])).coords)


def daily_mean(ds: xr.Dataset, min_hours: int = 12) -> xr.Dataset:
    """
    Daily means, stamped at 00:00: Hs in energy (rms), ``dir`` energy-weighted on the
    circle, the other variables plain means; NaN on days with fewer than *min_hours*
    hours of ``hs``.
    """
    means = ds.resample(time="1D").mean()
    out = {}
    for name in ds.data_vars:
        if name == "hs":
            out[name] = np.sqrt((ds["hs"] ** 2).resample(time="1D").mean())
        elif name == "dir":
            energy = (ds["hs"] ** 2).where(ds["dir"].notnull())
            rad = np.deg2rad(ds["dir"])
            east = (energy * np.sin(rad)).resample(time="1D").sum()
            north = (energy * np.cos(rad)).resample(time="1D").sum()
            out[name] = (np.rad2deg(np.arctan2(east, north)) % 360).where(means["dir"].notnull())
        else:
            out[name] = means[name]
    enough = ds["hs"].notnull().resample(time="1D").sum() >= min_hours
    out = xr.Dataset(out).where(enough)
    return out.assign_coords({k: v for k, v in ds.coords.items() if "time" not in v.dims})


def daily_reconstruction(
    years: Iterable[int],
    n: int,
    *,
    metamodel: str,
    offshore_name: str,
    sites: list[str],
    resources: mm.ReconstructionResources,
    wl: float | str = 0.0,
) -> xr.Dataset:
    """
    The bulk reconstruction (``wl`` a constant or ``"forcing"``, depth cap as configured) as daily means,
    one year at a time (each year is read from, or added to, the reconstruction store;
    no spectra are stored). *resources* from ``reconstruction_resources(...,
    save_spectra=False)``.
    """
    chunks = []
    for year in years:
        hourly = mm.reconstruct(str(year), n, metamodel=metamodel, offshore_name=offshore_name, spectral=False,
                                wl=wl, sites=sites, resources=resources, save_spectra=False)
        chunks.append(daily_mean(hourly[["hs", "tp", "dir"]]).load())
        logger.info("%s %s: %d days", offshore_name, year, chunks[-1].sizes["time"])
    return xr.concat(chunks, dim="time")


def dynamic_daily(year: int | str, offshore_name: str, wind: bool, sites: list[str] | None = None,
                  variables: Iterable[str] = ("hs", "tp", "dir")) -> xr.Dataset:
    """
    Daily means (:func:`daily_mean`) of the dynamic run of *year* (08), at *sites* (all
    if None). Non-converged hours are NaN; a day needs 12 valid hours.
    """
    path = sim.cases_dir("dynamic", offshore=offshore_name, wind=wind) / f"Dynamic_Cases_{year}.nc"
    with xr.open_dataset(path) as ds:
        ds = ds[list(variables)].sel(time=str(year))
        if sites is not None:
            ds = ds.sel(sites=sites)
        return daily_mean(ds.load())


def shared_valid(datasets: dict[str, xr.Dataset]) -> dict[str, xr.Dataset]:
    """
    Every dataset on the sites and times they all have, NaN wherever one of them has no
    ``hs``: scores of different estimates then use the same pairs.
    """
    sites = [s for s in next(iter(datasets.values())).sites.values
             if all(s in ds.sites.values for ds in datasets.values())]
    aligned = xr.align(*(ds.sel(sites=sites) for ds in datasets.values()), join="inner")
    valid = np.logical_and.reduce([ds["hs"].transpose("time", "sites").notnull().values for ds in aligned])
    mask = xr.DataArray(valid, coords={"time": aligned[0].time, "sites": aligned[0].sites}, dims=("time", "sites"))
    return {name: ds.where(mask) for name, ds in zip(datasets, aligned)}


def annual_hs(datasets: dict[str, xr.Dataset]) -> pd.DataFrame:
    """
    Yearly mean and 99th percentile of daily Hs over the sites and days every dataset has
    (:func:`shared_valid`; columns ``(name, stat)``, index: year).
    """
    rows = {}
    for name, ds in shared_valid({k: v[["hs"]] for k, v in datasets.items()}).items():
        stacked = ds["hs"].transpose("time", "sites").to_pandas().stack()
        by_year = stacked.groupby(stacked.index.get_level_values(0).year)
        rows[(name, "mean")] = by_year.mean()
        rows[(name, "p99")] = by_year.quantile(0.99)
    return pd.DataFrame(rows).rename_axis("year")

def pooled_metrics(reference: xr.Dataset, estimates: dict[str, xr.Dataset],
                   variables: Iterable[str] = ("hs", "tp", "dir")) -> pd.DataFrame:
    """Metrics of every site-time pair pooled (reference first), one row per estimate and variable."""
    rows = []
    for name, estimate in estimates.items():
        ref_ds, est_ds = val.align_pair(reference, estimate)
        for var in variables:
            ref = ref_ds[var].transpose("time", "sites").values.ravel()
            est = est_ds[var].transpose("time", "sites").values.ravel()
            ok = np.isfinite(ref) & np.isfinite(est)
            rows.append({"model": name, "variable": var, "n": int(ok.sum()),
                         **val.compute_metrics(ref[ok], est[ok], var)})
    return pd.DataFrame(rows)


def _difference(estimate: np.ndarray, reference: np.ndarray, variable: str) -> np.ndarray:
    """Estimate minus reference; directions on the circle (-180, 180]."""
    diff = estimate - reference
    return (diff + 180) % 360 - 180 if val.PARAMETERS[variable]["circular"] else diff


def wind_at(sites: xr.Dataset, wind: xr.Dataset) -> xr.Dataset:
    """ERA5 10 m wind at the sites and times of *sites*: ``speed`` and ``dir`` (nautical, coming from)."""
    local = wind.interp(longitude=sites.site_longitude, latitude=sites.site_latitude).interp(time=sites.time).load()
    return xr.Dataset({"speed": np.hypot(local.u10, local.v10),
                       "dir": np.rad2deg(np.arctan2(-local.u10, -local.v10)) % 360})


def errors_by_wind(observed: xr.Dataset, estimates: dict[str, xr.Dataset], local_wind: xr.Dataset, variable: str,
                   speed_bins: Iterable[float] = (0, 5, 10, 15, 20, 40),
                   angle_bins: Iterable[float] = (0, 45, 90, 135, 180)) -> pd.DataFrame:
    """
    Errors of *variable* (estimate minus observed) pooled over sites and times, binned by
    local wind speed and by the angle between the wind and the observed wave direction
    (0 = wind blowing with the waves). Same pairs for every estimate (use
    :func:`shared_valid` first).

    Returns
    -------
    pandas.DataFrame
        ``model``, ``by`` (``speed`` or ``angle``), ``bin``, ``n``, ``bias``, ``mae``, ``rmse``.
    """
    dims = ("time", "sites")
    angle = np.abs(_difference(local_wind["dir"].transpose(*dims).values, observed["dir"].transpose(*dims).values, "dir"))
    keys = {"speed": pd.cut(local_wind["speed"].transpose(*dims).values.ravel(), list(speed_bins)),
            "angle": pd.cut(angle.ravel(), list(angle_bins), include_lowest=True)}
    rows = []
    for name, estimate in estimates.items():
        error = _difference(estimate[variable].transpose(*dims).values, observed[variable].transpose(*dims).values,
                            variable).ravel()
        for by, key in keys.items():
            frame = pd.DataFrame({"bin": key, "error": error}).dropna()
            for bin_, sub in frame.groupby("bin", observed=True):
                e = sub["error"].to_numpy()
                rows.append({"model": name, "by": by, "bin": str(bin_), "n": len(e), "bias": e.mean(),
                             "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean())})
    return pd.DataFrame(rows)


def turning_toward_wind(without: xr.Dataset, with_wind: xr.Dataset, local_wind: xr.Dataset,
                        speed_bins: Iterable[float] = (0, 5, 10, 15, 20, 40)) -> pd.DataFrame:
    """
    How much wind turns the mean direction, per local wind speed: mean absolute change and
    mean change toward the wind side (positive: the direction turns toward the wind).
    """
    dims = ("time", "sites")
    change = _difference(with_wind["dir"].transpose(*dims).values, without["dir"].transpose(*dims).values, "dir")
    side = np.sign(_difference(local_wind["dir"].transpose(*dims).values, without["dir"].transpose(*dims).values, "dir"))
    frame = pd.DataFrame({"speed": pd.cut(local_wind["speed"].transpose(*dims).values.ravel(), list(speed_bins)),
                          "change": change.ravel(), "toward": (change * side).ravel()}).dropna()
    return frame.groupby("speed", observed=True).agg(n=("change", "size"), abs_change=("change", lambda x: x.abs().mean()),
                                                     toward_wind=("toward", "mean"))


def plot_buoy_scores(table: pd.DataFrame, variable: str = "hs",
                     metrics: Iterable[str] = ("bias", "rmse", "r")) -> Figure:
    """Bars of *metrics* per buoy (``group``) and estimate (``model``) from a ``metrics_summary`` table."""
    sub = table[table["variable"] == variable]
    metrics = [m for m in metrics if sub[m].notna().any()]  # no r for directions
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        sub.pivot_table(index="group", columns="model", values=metric).plot.bar(ax=ax, legend=False, width=0.8)
        unit = val.PARAMETERS[variable]["units"] if metric in ("bias", "rmse") else ""
        ax.set(title=f"{val.PARAMETERS[variable]['label']} {metric}", ylabel=f"{metric} {f'({unit})' if unit else ''}",
               xlabel="")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.grid(alpha=0.3, axis="y")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def headline(tables: dict[str, pd.DataFrame], variables: Iterable[str] = ("hs", "tp", "dir"),
             columns: Iterable[str] = ("n", "bias", "rmse", "r")) -> pd.DataFrame:
    """
    One table from several ``metrics_summary``-like tables (``{question: table}``): pooled
    rows (``group`` absent or one per question are kept as they are), *variables* only.
    """
    rows = []
    for question, table in tables.items():
        sub = table[table["variable"].isin(list(variables))]
        keep = [c for c in ("model", "part", "group") if c in sub]
        rows.append(sub[keep + ["variable"] + [c for c in columns if c in sub]].assign(question=question))
    out = pd.concat(rows, ignore_index=True)
    return out.set_index(["question"] + [c for c in ("model", "part", "group") if c in out] + ["variable"])


#: ERA5 variables read at the delivered boundary points (Earth Data Hub names).
ERA5_POINT_VARS = ("swh", "pp1d", "mwp", "mp1", "mp2", "mwd")


def era5_at_boundary_points(period: slice, path: str | Path = "inputs/Delivery/processed/ERA5_at_boundary_points.nc",
                            overwrite: bool = False) -> xr.Dataset:
    """
    Hourly ERA5 waves (:data:`ERA5_POINT_VARS`) at the nearest grid node of each delivered
    boundary point over *period*, kept in *path*; ``grid_km`` = node to point distance.
    Needs ``EDH_API_KEY``.
    """
    from bluemath_tk.waves.hywaves.offshore import open_era5_waves

    path = resolve(path)
    if path.exists() and not overwrite:
        return xr.open_dataset(path).load()
    points = boundary()
    lon = xr.DataArray(points.lon.values % 360, dims="point")
    lat = xr.DataArray(points.lat.values, dims="point")
    era5 = open_era5_waves()[list(ERA5_POINT_VARS)].sel(valid_time=period)
    era5 = era5.sel(longitude=lon, latitude=lat, method="nearest").load().rename(valid_time="time")
    era5["grid_km"] = ("point", np.hypot(*(_xy_km(era5.longitude.values, era5.latitude.values)
                                           - _xy_km(lon.values, lat.values)).T))
    path.parent.mkdir(parents=True, exist_ok=True)
    era5.to_netcdf(path)
    return era5


def _daily(hourly: pd.DataFrame, how: str | int) -> pd.DataFrame:
    """Daily ``mean`` / ``max`` of an hourly ``(time, point)`` table, or its value at hour *how*."""
    if how == "mean":
        return hourly.resample("1D").mean()
    if how == "max":
        return hourly.resample("1D").max()
    out = hourly[hourly.index.hour == how]
    return out.set_axis(out.index.normalize())


def aggregation_match(delivered: xr.Dataset, era5: xr.Dataset, pairs: dict[str, Iterable[str]],
                      aggregations: Iterable[str | int] = ("mean", "max", 0, 6, 12, 18)) -> pd.DataFrame:
    """
    How well each ERA5 variable, aggregated to days in each way, matches each delivered
    boundary variable (``pairs``: delivered name -> ERA5 names), at the same points.

    Returns
    -------
    pandas.DataFrame
        ``delivered``, ``era5``, ``aggregation``, ``r`` (median over the points; NaN for
        directions), ``bias`` (ERA5 - delivered) and ``mae``.
    """
    rows = []
    for name, candidates in pairs.items():
        ref = delivered[name].transpose("time", "point").to_pandas()
        for var in candidates:
            hourly = era5[var].transpose("time", "point").to_pandas()
            for how in aggregations:
                est = _daily(hourly, how).reindex(ref.index)
                diff = est.to_numpy() - ref.to_numpy()
                if name == "dir":
                    diff = (diff + 180) % 360 - 180
                r = np.nan if name == "dir" else float(np.nanmedian(est.corrwith(ref)))
                rows.append({"delivered": name, "era5": var, "aggregation": str(how), "r": r,
                             "bias": float(np.nanmean(diff)), "mae": float(np.nanmean(np.abs(diff)))})
    return pd.DataFrame(rows)


def lag_correlation(delivered: xr.DataArray, era5: xr.DataArray, lags_h: Iterable[int]) -> pd.Series:
    """Median (over points) correlation of the delivered daily series with the ERA5 daily mean shifted by each lag (hours)."""
    ref = delivered.transpose("time", "point").to_pandas()
    hourly = era5.transpose("time", "point").to_pandas()
    out = {}
    for lag in lags_h:
        est = hourly.shift(freq=pd.Timedelta(hours=lag)).resample("1D").mean().reindex(ref.index)
        out[lag] = float(np.nanmedian(est.corrwith(ref)))
    return pd.Series(out, name="r").rename_axis("lag_h")


def collapsed_days(his: xr.Dataset, below_m: float = 0.05, share: float = 0.25) -> pd.Series:
    """Days where more than *share* of the delivered 8 m points have Hs below *below_m* (value: that share)."""
    low = (his["hs"] < below_m).mean("stations").to_series()
    return low[low > share]


def nearest_his(site_ids: list[str], period: str | slice | None = None) -> xr.Dataset:
    """
    The delivered point nearest to each site (e.g. a buoy), on those site ids; ``his_km``
    (distance) and ``his_station`` as site coordinates.
    """
    his = open_his()
    meta = site_meta(site_ids)
    site_xy = _xy_km(meta.site_longitude.values, meta.site_latitude.values)
    his_xy = _xy_km(his.lon.values, his.lat.values)
    dist = np.hypot(site_xy[:, None, 0] - his_xy[None, :, 0], site_xy[:, None, 1] - his_xy[None, :, 1])
    station = dist.argmin(axis=1)
    if period is not None:
        his = his.sel(time=period)
    out = his.isel(stations=station).drop_vars(["lon", "lat"]).rename(stations="sites")
    out = out.assign_coords(sites=site_ids).load().assign_coords(meta.coords)
    return out.assign_coords(his_km=("sites", dist[np.arange(len(station)), station]),
                             his_station=("sites", station))


def sites_near(matches: pd.DataFrame, places: dict[str, tuple[float, float]]) -> dict[str, str]:
    """The matched site nearest to each named ``(lon, lat)`` place."""
    meta = site_meta(list(matches["site"]))
    xy = _xy_km(meta.site_longitude.values, meta.site_latitude.values)
    out = {}
    for name, (lon, lat) in places.items():
        out[name] = str(meta.sites.values[np.argmin(np.hypot(*(xy - _xy_km([lon], [lat])).T))])
    return out


def goal_metrics(reference: xr.Dataset, estimate: xr.Dataset,
                 variables: Iterable[str] = ("hs", "tp", "dir")) -> pd.DataFrame:
    """Metrics per goal (reference first) on the shared times of two ``(goal, time)`` datasets."""
    times = reference.get_index("time").intersection(estimate.get_index("time"))
    rows = []
    for goal in reference.goal.values:
        for var in variables:
            ref = reference[var].sel(goal=goal, time=times).values
            est = estimate[var].sel(goal=goal, time=times).values
            rows.append({"goal": int(goal), "variable": var, **val.compute_metrics(ref, est, var),
                         "ref_mean": np.nanmean(ref), "est_mean": np.nanmean(est)})
    return pd.DataFrame(rows)


def site_metrics(reference: xr.Dataset, estimate: xr.Dataset, matches: pd.DataFrame,
                 variables: Iterable[str] = ("hs", "tp", "dir")) -> pd.DataFrame:
    """
    Metrics per site of *matches* (reference first) on the shared times, with ``along_km``.

    Returns
    -------
    pandas.DataFrame
        ``site``, ``along_km``, ``variable``, ``n`` and :data:`utils.validation.METRICS`,
        plus ``ref_mean``, ``est_mean``, ``ref_p99``, ``est_p99`` (``hs`` only, NaN otherwise).
    """
    sites = [site for site in matches["site"] if site in reference.sites.values and site in estimate.sites.values]
    reference, estimate = val.align_pair(reference.sel(sites=sites), estimate.sel(sites=sites))
    along = matches.set_index("site")["along_km"]
    rows = []
    for site in reference.sites.values:
        for var in variables:
            ref = reference[var].sel(sites=site).values
            est = estimate[var].sel(sites=site).values
            row = {"site": site, "along_km": along[site], "variable": var,
                   **val.compute_metrics(ref, est, var)}
            if var == "hs":
                ok = np.isfinite(ref) & np.isfinite(est)
                row.update(ref_mean=ref[ok].mean(), est_mean=est[ok].mean(),
                           ref_p99=np.quantile(ref[ok], 0.99), est_p99=np.quantile(est[ok], 0.99))
            rows.append(row)
    return pd.DataFrame(rows)


def plot_along_coast(tables: dict[str, pd.DataFrame], reference_label: str, *,
                     window_km: float = 10.0) -> Figure:
    """
    Hs along the 8 m line: mean and 99th percentile of each table's reference and estimate,
    then bias, RMSE and r of each table, smoothed over *window_km*.
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    first = next(iter(tables.values()))
    first = first[first["variable"] == "hs"].sort_values("along_km")

    def smooth(table: pd.DataFrame, column: str) -> pd.Series:
        series = table.set_index("along_km")[column]
        step = max(np.median(np.diff(series.index)), 1e-3)
        return series.rolling(max(int(window_km / step), 1), center=True, min_periods=1).median()

    for column, style in (("ref_mean", "-"), ("ref_p99", "--")):
        axes[0].plot(first["along_km"], smooth(first, column), "k" + style,
                     label=f"{reference_label} {column[4:]}")
    for (label, table), color in zip(tables.items(), plt.cm.tab10.colors):
        hs = table[table["variable"] == "hs"].sort_values("along_km")
        for column, style in (("est_mean", "-"), ("est_p99", "--")):
            axes[0].plot(hs["along_km"], smooth(hs, column), style, color=color, label=f"{label} {column[4:]}")
        for ax, metric in zip(axes[1:], ("bias", "rmse", "r2")):
            ax.plot(hs["along_km"], smooth(hs, metric), color=color, label=label)
    axes[0].set_ylabel("Hs (m)")
    for ax, name in zip(axes[1:], ("Hs bias (m)", "Hs RMSE (m)", "Hs R²")):
        ax.set_ylabel(name)
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[-1].set_xlabel("Distance along the 8 m line from Long Bay (km)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.suptitle(f"Daily Hs at 8 m against {reference_label}, {window_km:.0f} km running median")
    fig.tight_layout()
    return fig


def plot_series(datasets: dict[str, xr.Dataset], sites: dict[str, str] | list[str], period: str | slice,
                variables: Iterable[str] = ("hs", "tp", "dir")) -> Figure:
    """Time series of *variables* at *sites* (``{title: site}`` or a list) over *period*, one column per site."""
    variables = list(variables)
    titles = sites if isinstance(sites, dict) else {site: site for site in sites}
    sites = list(titles.values())
    fig, axes = plt.subplots(len(variables), len(sites), figsize=(5 * len(sites), 2.6 * len(variables)),
                             sharex=True, squeeze=False)
    for j, site in enumerate(sites):
        for i, var in enumerate(variables):
            ax = axes[i, j]
            for label, ds in datasets.items():
                if site in ds.sites.values and var in ds:
                    series = ds[var].sel(sites=site, time=period)
                    ax.plot(series.time, series, ".-" if series.sizes["time"] < 200 else "-",
                            ms=3, lw=1, label=label)
            ax.set_ylabel(f"{val.PARAMETERS[var]['label']} ({val.PARAMETERS[var]['units']})")
            ax.grid(alpha=0.3)
        axes[0, j].set_title(f"{list(titles)[j]} ({site})" if list(titles)[j] != site else site)
    axes[0, 0].legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
