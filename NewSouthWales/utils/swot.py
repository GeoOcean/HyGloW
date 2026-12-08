"""SWOT KaRIn validation: the offshore hindcast at the goals and the
reconstruction on a 2 km grid over the output sites.

Driven by the ``swot`` block of the case JSON (:data:`DEFAULTS`). KaRIn values
are screened with the SWOT nadir altimeter of the same pass
(:func:`bluemath_tk.waves.altimetry.screen_with_nadir`: quality-0 artefacts
read 4-8 m in 2 m seas). SWOT is the reference of every metric (bias =
estimate - SWOT).

- Goals (07b section 6): :func:`goal_pairs` (KaRIn within ``goal_radius_km``
  of each goal node, one median per pass, with each offshore hindcast at the
  pass time), :func:`goal_metrics`.
- Output sites (notebook 10b): a fixed ``cell_km`` grid
  (:func:`grid`); only cells holding ok nodes of a configured set are kept
  (:func:`cell_nodes`, :func:`cells`). Each cell and pass gets the KaRIn
  pixels whose centre falls in it (:func:`swot_cells`, cached in
  ``tmp/swot/``, independent of model, MDA and set) and, per set, the
  ``node_statistic`` of the reconstruction at its nodes at the pass time
  (:func:`cell_pairs`), with the offshore hindcast at the nearest goal as
  baseline. Then :func:`metrics_cells`, :func:`metrics_groups`,
  :func:`buoy_metrics` (SWOT, buoy and reconstruction on the same passes),
  :func:`set_ranking` (sets on their shared cells and passes),
  :func:`coverage` and :func:`save` (``outputs/swot_validation/``).

Method: :mod:`bluemath_tk.waves.altimetry`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import xarray as xr
from bluemath_tk.core.metrics import compute_metrics
from bluemath_tk.waves.altimetry import (
    SquareGrid,
    altimeter_in_box,
    altimeter_near_points,
    altimeter_passes,
    collocate,
    grid_passes,
    haversine_km,
    open_altimeter,
    screen_with_nadir,
    swot_nadir,
)
from bluemath_tk.waves.hywaves.resources import ReconstructionResources

from utils import metamodel as mm
from utils import validation as val
from utils.calibration import goal_nodes
from utils.config import SWOT, open_offshore_waves, resolve, simulation_model
from utils.geometry import site_meta

logger = logging.getLogger("hywaves.swot")

#: Defaults of the ``swot`` block (the case JSON overrides them).
DEFAULTS: dict[str, Any] = {
    "data_path": "https://geoocean.unican.es/zarr/SWOT/swot_karin_windwave.zarr",
    "nadir_path": "https://geoocean.unican.es/zarr/IMOS/imos_altimeter_dm00.zarr",
    "period": ["2023-07-01", "2026-01-31"],
    "min_dist2coast_km": 2.0,
    "nadir": {"radius_km": 100.0, "window": "15min", "tol_m": 0.75, "tol_rel": 0.25, "min_depth": 10.0},
    "goal_radius_km": 5.0,
    "cell_km": 2.0,
    "sets": ["isobaths", "buoys"],
    "offshore": ["WHACS_cal", "WHACS"],
    "spectral": False,
    "node_statistic": "median",
    "min_passes": 20,
    "max_screened": 0.25,
    "hs_min": 1.0,
}
#: Metrics of every table (reference = SWOT, or the buoy in :func:`buoy_metrics`).
METRICS: tuple[str, ...] = ("bias", "rmse", "si", "r", "slope")
#: Largest gap between a pass and the hindcast / buoy time used.
MAX_TIME_DIFF = "30min"


def config() -> dict[str, Any]:
    """The ``swot`` block over :data:`DEFAULTS` (``nadir`` merged key by key)."""
    cfg = {**DEFAULTS, **SWOT}
    cfg["nadir"] = {**DEFAULTS["nadir"], **SWOT.get("nadir", {})}
    return cfg


def period() -> slice:
    """``period`` as a slice."""
    start, end = config()["period"]
    return slice(start, end)


def _open(path: str):
    return open_altimeter(path if "://" in str(path) else str(resolve(path)))


def open_karin():
    """The SWOT KaRIn store (``data_path``)."""
    return _open(config()["data_path"])


def open_nadir():
    """The IMOS store holding the SWOT nadir altimeter (``nadir_path``)."""
    return _open(config()["nadir_path"])


def _screen(values: pd.DataFrame, nadir: pd.DataFrame) -> pd.DataFrame:
    n = config()["nadir"]
    return screen_with_nadir(values, nadir, radius_km=float(n["radius_km"]), window=n["window"],
                             tol_m=float(n["tol_m"]), tol_rel=float(n["tol_rel"]))


def _nadir(lon_range: tuple[float, float], lat_range: tuple[float, float]) -> pd.DataFrame:
    n = config()["nadir"]
    return swot_nadir(open_nadir(), lon_range, lat_range, margin_km=float(n["radius_km"]),
                      time=period(), min_depth=n["min_depth"])


def output_dir() -> Path:
    """``outputs/swot_validation/`` (created)."""
    path = resolve("outputs/swot_validation")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    return compute_metrics(reference=reference, estimate=estimate, metrics=METRICS)


# ---------------------------------------------------------------------------
# Goals (07b section 6)
# ---------------------------------------------------------------------------


def goal_passes(offshore_name: str, *, refresh: bool = False) -> pd.DataFrame:
    """
    KaRIn passes at each goal node of *offshore_name*, screened.

    Pixels within ``goal_radius_km`` (quality 0, ``min_dist2coast_km``), one
    median per pass (a median of 0 is a failed retrieval and is dropped),
    then the nadir screen. Cached in
    ``outputs/calibration/{offshore}/swot_passes.csv``.

    Returns
    -------
    pandas.DataFrame
        ``goal``, ``time``, ``hs``, ``hs_std``, ``n``, ``lon``, ``lat``,
        ``nadir_hs``, ``nadir_n``, ``ok``.
    """
    cfg = config()
    path = resolve(f"outputs/calibration/{offshore_name}/swot_passes.csv")
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["time"], dtype={"goal": str})
    nodes = goal_nodes(offshore_name)
    pixels = altimeter_near_points(
        open_karin(), nodes["lon"], nodes["lat"], radius_km=float(cfg["goal_radius_km"]),
        time=period(), flags=(1,), min_dist2coast=float(cfg["min_dist2coast_km"]),
    )
    nadir = _nadir((nodes["lon"].min(), nodes["lon"].max()), (nodes["lat"].min(), nodes["lat"].max()))
    chunks = []
    for k, gid in enumerate(nodes.index):
        passes = altimeter_passes(pixels[pixels["point"] == k], min_points=1)
        passes = passes[passes["hs"] > 0]
        screened = _screen(passes, nadir).drop(columns=["distance_km", "depth", "satellite"])
        chunks.append(screened.reset_index().assign(goal=str(gid)))
        logger.info("Goal %s: %d KaRIn passes, %d screened out", gid, len(passes), int((~screened["ok"]).sum()))
    out = pd.concat(chunks, ignore_index=True)
    out = out[["goal", *[c for c in out.columns if c != "goal"]]]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def goal_pairs(offshore_names: Iterable[str], *, refresh: bool = False) -> pd.DataFrame:
    """
    Screened KaRIn passes at the goal nodes with each offshore hindcast.

    The passes are read at the nodes of the first name; the other names must
    use the same nodes (e.g. ``WHACS`` and ``WHACS_cal``).

    Returns
    -------
    pandas.DataFrame
        :func:`goal_passes` (``ok`` rows) with ``swot_hs`` and one Hs column
        per offshore name (nearest hour within 30 min).
    """
    names = list(offshore_names)
    nodes = goal_nodes(names[0])
    for name in names[1:]:
        if not np.allclose(goal_nodes(name).loc[nodes.index].to_numpy(), nodes.to_numpy()):
            raise ValueError(f"{name} has other goal nodes than {names[0]}: compare them separately")
    passes = goal_passes(names[0], refresh=refresh)
    passes = passes[passes["ok"]].rename(columns={"hs": "swot_hs"})
    chunks = []
    for gid, group in passes.groupby("goal", sort=False):
        rows = group.set_index("time")
        for name in names:
            series = open_offshore_waves(name)["hs"].sel(goal=int(gid))
            series = series.drop_vars([c for c in series.coords if c != "time"]).load().to_dataframe()
            hs = collocate(series, rows[["swot_hs"]], max_time_diff=MAX_TIME_DIFF)["hs"]
            rows[name] = hs.reindex(rows.index)
        chunks.append(rows.reset_index())
    return pd.concat(chunks, ignore_index=True)


def goal_metrics(
    pairs: pd.DataFrame,
    offshore_names: Iterable[str],
    probabilities: tuple[float, ...] = (0.5, 0.9, 0.99),
) -> pd.DataFrame:
    """
    Per goal and offshore name: metrics against SWOT and quantile errors.

    Returns
    -------
    pandas.DataFrame
        ``goal``, ``estimate``, ``n``, :data:`METRICS` on all passes, ``n_high``
        and ``bias_high`` / ``rmse_high`` on SWOT Hs >= ``hs_min``, and
        ``q{p}``: hindcast - SWOT Hs at that quantile (m).
    """
    hs_min = float(config()["hs_min"])
    rows = []
    for gid, group in pairs.groupby("goal", sort=False):
        for name in offshore_names:
            ok = group[["swot_hs", name]].dropna()
            ref, est = ok["swot_hs"].to_numpy(), ok[name].to_numpy()
            row = {"goal": gid, "estimate": name, **_metrics(ref, est)}
            high = ref >= hs_min
            hm = compute_metrics(ref[high], est[high], ("bias", "rmse"))
            row |= {"n_high": hm["n"], "bias_high": hm["bias"], "rmse_high": hm["rmse"]}
            for p in probabilities:
                row[f"q{100 * p:g}"] = np.quantile(est, p) - np.quantile(ref, p) if len(ref) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Output sites on a fixed grid (notebook 10b)
# ---------------------------------------------------------------------------


def node_table(sets: Iterable[str] | None = None) -> pd.DataFrame:
    """
    The nodes validated: per set, the sites it can reconstruct.

    Returns
    -------
    pandas.DataFrame
        One row per site and set: ``set``, ``site``, ``lon``, ``lat``,
        ``source``, ``label`` (isobath, polygon, ``waves`` for buoys),
        ``depth`` (mesh).
    """
    chunks = []
    for name in sets if sets is not None else config()["sets"]:
        meta = site_meta(mm.reconstruction_sites(name))
        chunks.append(pd.DataFrame({
            "set": name, "site": meta["sites"].values,
            "lon": meta["site_longitude"].values, "lat": meta["site_latitude"].values,
            "source": meta["site_source"].values, "label": meta["site_label"].values,
            "depth": meta["site_mesh_depth"].values,
        }))
    return pd.concat(chunks, ignore_index=True)


def grid(nodes: pd.DataFrame | None = None) -> SquareGrid:
    """The ``cell_km`` grid over the nodes (UTM of their centre)."""
    nodes = node_table() if nodes is None else nodes
    return SquareGrid.around(nodes["lon"], nodes["lat"], float(config()["cell_km"]))


def cell_nodes() -> tuple[pd.DataFrame, SquareGrid]:
    """:func:`node_table` with each node's cell (``i``, ``j``, ``cell`` = ``"i_j"``), and the grid."""
    nodes = node_table()
    g = grid(nodes)
    i, j = g.index(nodes["lon"].to_numpy(), nodes["lat"].to_numpy())
    return nodes.assign(i=i, j=j, cell=[f"{a}_{b}" for a, b in zip(i, j)]), g


def _majority(values: pd.Series) -> str:
    return str(values.value_counts().index[0])


def cells() -> pd.DataFrame:
    """
    The kept cells: those holding at least one node of a configured set.

    Returns
    -------
    pandas.DataFrame
        One row per cell: ``cell``, ``i``, ``j``, ``lon``, ``lat`` (centre),
        ``group`` (the most common label of its nodes: isobath, polygon or
        ``waves``), ``labels`` (all, ``;``-joined), ``depth_min``,
        ``depth_max``, ``goal`` (nearest goal node of the first ``offshore``
        name), ``n_{set}`` (nodes per set).
    """
    nodes, g = cell_nodes()
    out = nodes.groupby(["cell", "i", "j"]).agg(
        group=("label", _majority),
        labels=("label", lambda v: ";".join(sorted(set(map(str, v))))),
        depth_min=("depth", "min"), depth_max=("depth", "max"),
    ).reset_index()
    counts = nodes.pivot_table(index="cell", columns="set", values="site", aggfunc="count", fill_value=0)
    out = out.join(counts.add_prefix("n_"), on="cell")
    out["lon"], out["lat"] = g.centre(out["i"].to_numpy(), out["j"].to_numpy())
    goals = goal_nodes(config()["offshore"][0])
    dist = np.stack([haversine_km(out["lon"].to_numpy(), out["lat"].to_numpy(), r.lon, r.lat)
                     for r in goals.itertuples()], axis=1)
    out["goal"] = goals.index.to_numpy()[dist.argmin(axis=1)]
    return out


def _cells_settings(g: SquareGrid, kept: pd.DataFrame) -> dict[str, Any]:
    cfg = config()
    digest = hashlib.sha256(",".join(sorted(kept["cell"])).encode()).hexdigest()[:16]
    return {"grid": [g.crs, g.x0, g.y0, g.size], "cells": digest, "period": cfg["period"],
            "data_path": cfg["data_path"], "nadir_path": cfg["nadir_path"],
            "min_dist2coast_km": cfg["min_dist2coast_km"], "nadir": cfg["nadir"]}


def swot_cells(*, refresh: bool = False) -> pd.DataFrame:
    """
    KaRIn per kept cell and pass, screened with the nadir.

    The pixels of the area (quality 0, ``min_dist2coast_km``, Hs > 0) whose
    centre falls in a kept cell, median per cell and pass
    (:func:`bluemath_tk.waves.altimetry.grid_passes`); every row then gets
    the nadir of the same pass and ``ok``. Cached in
    ``tmp/swot/swot_cells_{cell_km}km.parquet``, rebuilt when the grid, the
    kept cells, the period, the stores or the screen change.

    Returns
    -------
    pandas.DataFrame
        ``cell``, ``i``, ``j``, ``cycle``, ``pass``, ``time``, ``hs``,
        ``hs_std``, ``n`` (pixels), ``lon``, ``lat``, ``depth``,
        ``dist2coast``, ``nadir_hs``, ``nadir_n``, ``ok``.
    """
    cfg = config()
    kept = cells()
    g = grid()
    settings = _cells_settings(g, kept)
    path = resolve(f"tmp/swot/swot_cells_{float(cfg['cell_km']):g}km.parquet")
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and not refresh and json.loads(meta.read_text()) == settings:
        return pd.read_parquet(path)

    corners = g.corners(kept["i"].to_numpy(), kept["j"].to_numpy())
    lon_range = (float(corners[0].min()), float(corners[0].max()))
    lat_range = (float(corners[1].min()), float(corners[1].max()))
    pixels = altimeter_in_box(open_karin(), lon_range, lat_range, time=period(), flags=(1,),
                              min_dist2coast=float(cfg["min_dist2coast_km"]))
    pixels = pixels[pixels["hs"] > 0]
    values = grid_passes(pixels, g, cells=kept)
    values.insert(0, "cell", [f"{a}_{b}" for a, b in zip(values["i"], values["j"])])
    out = _screen(values, _nadir(lon_range, lat_range))
    logger.info("SWOT cells: %d pixels -> %d cell-passes in %d cells, %d screened out",
                len(pixels), len(out), out["cell"].nunique(), int((~out["ok"]).sum()))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    meta.write_text(json.dumps(settings))
    return out


def validated_nodes(set_name: str) -> pd.DataFrame:
    """:func:`cell_nodes` of one set in the cells with SWOT passes to score (``ok``, cell not ``screened``)."""
    nodes, _ = cell_nodes()
    swot = swot_cells()
    with_passes = set(swot.loc[swot["ok"], "cell"]) & _usable_cells()
    return nodes[(nodes["set"] == set_name) & nodes["cell"].isin(with_passes)].reset_index(drop=True)


def reconstruction_resources(set_name: str, n: int, offshore_name: str) -> ReconstructionResources:
    """:func:`utils.metamodel.reconstruction_resources` for :func:`cell_pairs` (:func:`validated_nodes`)."""
    return mm.reconstruction_resources(
        period(), n, metamodel=set_name, spectral=bool(config()["spectral"]),
        offshore_name=offshore_name, wl=0.0, save_spectra=False,
        sites=list(validated_nodes(set_name)["site"]),
    )


def _at_times(series: xr.DataArray, columns: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``(time, k)`` *series* at ``(columns[m], times[m])``; NaN outside or beyond 1 h gaps."""
    t = series["time"].values.astype("datetime64[ns]").astype("int64")
    x = times.astype("datetime64[ns]").astype("int64")
    right = np.clip(np.searchsorted(t, x), 1, len(t) - 1)
    left = right - 1
    w = (x - t[left]) / np.maximum(t[right] - t[left], 1)
    values = series.values
    out = values[left, columns] * (1 - w) + values[right, columns] * w
    hour = np.timedelta64(1, "h").astype("timedelta64[ns]").astype("int64")
    bad = (x < t[0]) | (x > t[-1]) | (t[right] - t[left] > hour)
    out[bad] = np.nan
    return out


def _statistic(values: pd.core.groupby.SeriesGroupBy) -> pd.Series:
    return values.median() if config()["node_statistic"] == "median" else values.mean()


def cell_pairs(
    set_name: str,
    n: int,
    *,
    resources: ReconstructionResources,
    offshore_names: Iterable[str] | None = None,
    chunk_sites: int = 1000,
) -> pd.DataFrame:
    """
    SWOT and the estimates of one set per cell and pass (``ok`` passes,
    cells not dropped as ``screened`` in :func:`coverage`).

    The reconstruction (bulk unless ``spectral``, ``wl=0``, depth cap as
    configured, read from or added to the cache) at :func:`validated_nodes`,
    linearly interpolated to the pass time; the cell value is
    the ``node_statistic`` of its nodes. Baseline: the offshore hindcast at
    the cell's nearest goal node, at the pass time.

    Parameters
    ----------
    set_name
        Metamodel set.
    n
        MDA size.
    resources
        From :func:`reconstruction_resources`.
    offshore_names
        Default ``offshore``.
    chunk_sites
        Sites read (and computed if missing) per call.

    Returns
    -------
    pandas.DataFrame
        ``set``, ``cell``, ``cycle``, ``pass``, ``time``, ``swot_hs``,
        ``n_pixels``, ``swot_spread``, ``nadir_hs``, ``group``, ``goal``,
        ``n_nodes`` and per offshore name: ``mm_{name}`` (cell value),
        ``mm_{name}_spread`` (std over the nodes), ``off_{name}``.
    """
    names = list(offshore_names if offshore_names is not None else config()["offshore"])
    nodes = validated_nodes(set_name)
    kept = cells()
    swot = swot_cells()
    swot = swot[swot["ok"] & swot["cell"].isin(set(nodes["cell"]))].reset_index(drop=True)
    pairs = swot[["cell", "cycle", "pass", "time"]].assign(
        set=set_name, swot_hs=swot["hs"], n_pixels=swot["n"], swot_spread=swot["hs_std"],
        nadir_hs=swot["nadir_hs"],
    ).merge(kept[["cell", "group", "goal"]], on="cell")
    pairs = pairs[["set", "cell", "cycle", "pass", "time", "swot_hs", "n_pixels", "swot_spread",
                   "nadir_hs", "group", "goal"]]
    if pairs.empty:
        raise ValueError(f"No scored SWOT pass in the cells of set {set_name!r} (see coverage())")
    requests = nodes[["site", "cell"]].merge(pairs[["cell"]].reset_index(), on="cell")
    times = pairs["time"].to_numpy()

    for name in names:
        values = np.full(len(requests), np.nan)
        sites = list(nodes["site"])
        for k in range(0, len(sites), chunk_sites):
            chunk = sites[k : k + chunk_sites]
            hs = mm.reconstruct(period(), n, metamodel=set_name, resources=resources,
                                spectral=bool(config()["spectral"]), offshore_name=name, wl=0.0,
                                sites=chunk, save_spectra=False)["hs"].transpose("time", "sites").load()
            column = {s: c for c, s in enumerate(hs["sites"].values)}
            mine = requests["site"].isin(column).to_numpy()
            cols = requests.loc[mine, "site"].map(column).to_numpy()
            values[mine] = _at_times(hs, cols, times[requests.loc[mine, "index"].to_numpy()])
        per_node = requests.assign(hs=values).groupby("index")["hs"]
        pairs[f"mm_{name}"] = _statistic(per_node).reindex(pairs.index)
        pairs[f"mm_{name}_spread"] = per_node.std().reindex(pairs.index)
        pairs["n_nodes"] = per_node.count().reindex(pairs.index).fillna(0).astype(int)

        offshore = open_offshore_waves(name)["hs"]
        hindcast = offshore.drop_vars([c for c in offshore.coords if c not in ("time", "goal")])
        hindcast = hindcast.sel(time=slice(times.min() - np.timedelta64(1, "h"),
                                           times.max() + np.timedelta64(1, "h"))).load()
        goal_col = {str(g): c for c, g in enumerate(hindcast["goal"].values)}
        pairs[f"off_{name}"] = _at_times(hindcast.transpose("time", "goal"),
                                         pairs["goal"].astype(str).map(goal_col).to_numpy(), times)
    logger.info("Set %s: %d cell-passes in %d cells", set_name, len(pairs), pairs["cell"].nunique())
    return pairs


def estimate_columns(pairs: pd.DataFrame) -> list[str]:
    """The estimate columns of :func:`cell_pairs` (``mm_*`` and ``off_*``, no spreads)."""
    return [c for c in pairs if (c.startswith("mm_") or c.startswith("off_")) and not c.endswith("_spread")]


def _table(pairs: pd.DataFrame, by: list[str], reference: str = "swot_hs",
           estimates: list[str] | None = None) -> pd.DataFrame:
    hs_min = float(config()["hs_min"])
    rows = []
    for key, group in pairs.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for est in estimates or estimate_columns(pairs):
            for subset, part in (("all", group), (f"hs>={hs_min:g}", group[group[reference] >= hs_min])):
                m = _metrics(part[reference].to_numpy(), part[est].to_numpy())
                rows.append({**dict(zip(by, key)), "estimate": est, "subset": subset, **m})
    return pd.DataFrame(rows)


def metrics_cells(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Per cell, estimate and subset (all passes, SWOT Hs >= ``hs_min``).

    Bias per cell is meaningful; RMSE carries the KaRIn noise of a single
    pixel (read it pooled, :func:`metrics_groups`). Metrics of cells with
    fewer than ``min_passes`` pairs are NaN (``n`` kept).
    """
    out = _table(pairs, ["set", "cell"])
    out.loc[out["n"] < int(config()["min_passes"]), list(METRICS)] = np.nan
    return out


def metrics_groups(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Pooled over the pairs of a group: the whole set, each ``group`` (isobath,
    polygon, buoys) and each nearest ``goal``.

    Returns
    -------
    pandas.DataFrame
        ``set``, ``by`` (``set``/``group``/``goal``), ``name``, ``cells``,
        ``estimate``, ``subset``, ``n`` and :data:`METRICS`.
    """
    chunks = []
    for by in ("set", "group", "goal"):
        key = ["set"] if by == "set" else ["set", by]
        table = _table(pairs, key)
        cells_n = pairs.groupby(key)["cell"].nunique().rename("cells").reset_index()
        table = table.merge(cells_n, on=key)
        table["name"] = table["set"] if by == "set" else table[by].astype(str)
        chunks.append(table.assign(by=by).drop(columns=[c for c in ("group", "goal") if c in table]))
    out = pd.concat(chunks, ignore_index=True)
    return out[["set", "by", "name", "cells", "estimate", "subset", "n", *METRICS]]


def buoy_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    *pairs* of the cells that hold a buoy, with the buoy Hs at the pass time.

    ``buoy_hs`` is the median of the buoys in the cell (nearest record within
    30 min); ``buoys`` lists them.
    """
    nodes, _ = cell_nodes()
    buoys = nodes[(nodes["source"] == "buoy") & nodes["cell"].isin(set(pairs["cell"]))]
    sites = val.buoys_with_hs(period(), sorted(set(buoys["site"])))
    if not sites:
        return pairs.iloc[:0].assign(buoy_hs=pd.Series(dtype=float), buoys="")
    record = val.load_buoy_observations(period(), sites, variables=["hs"])["hs"]
    record = record.transpose("time", "sites").load()
    tolerance = pd.Timedelta(MAX_TIME_DIFF)
    chunks = []
    for cell, group in buoys.groupby("cell"):
        here = pairs[pairs["cell"] == cell]
        present = [s for s in group["site"].drop_duplicates() if s in record["sites"].values]
        if not present or here.empty:
            continue
        series = record.sel(sites=present).to_pandas().dropna(how="all").sort_index()
        near = series.reindex(pd.DatetimeIndex(here["time"]), method="nearest", tolerance=tolerance)
        chunks.append(here.assign(buoy_hs=near.median(axis=1).to_numpy(), buoys=";".join(present)))
    return pd.concat(chunks, ignore_index=True) if chunks else pairs.iloc[:0].assign(buoy_hs=np.nan, buoys="")


def buoy_metrics(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Per buoy cell, on the passes where SWOT, the buoy and the estimate all
    have a value: SWOT vs buoy (how far SWOT can be trusted there), estimate
    vs SWOT and estimate vs buoy.

    Returns
    -------
    pandas.DataFrame
        ``set``, ``cell``, ``buoys``, ``comparison`` (``swot~buoy``,
        ``{estimate}~swot``, ``{estimate}~buoy``: estimate ~ reference;
        the estimate rows on the passes all three have), ``n`` and :data:`METRICS`.
    """
    pairs = buoy_pairs(pairs)
    rows = []
    for (set_name, cell, buoys), group in pairs.groupby(["set", "cell", "buoys"]):
        both = group[["swot_hs", "buoy_hs"]].dropna()
        rows.append({"set": set_name, "cell": cell, "buoys": buoys, "comparison": "swot~buoy",
                     **_metrics(both["buoy_hs"].to_numpy(), both["swot_hs"].to_numpy())})
        for est in estimate_columns(pairs):
            ok = group[["swot_hs", "buoy_hs", est]].dropna()
            for reference, label in (("swot_hs", "swot"), ("buoy_hs", "buoy")):
                rows.append({"set": set_name, "cell": cell, "buoys": buoys, "comparison": f"{est}~{label}",
                             **_metrics(ok[reference].to_numpy(), ok[est].to_numpy())})
    return pd.DataFrame(rows)


def set_ranking(pairs: Mapping[str, pd.DataFrame], offshore_name: str) -> pd.DataFrame:
    """
    The sets on the cells and passes they all share (``mm_{offshore_name}``).

    Returns
    -------
    pandas.DataFrame
        One row per set and subset: ``set``, ``subset``, ``cells``, ``n`` and
        :data:`METRICS`; empty when the sets share no cell.
    """
    key = ["cell", "cycle", "pass"]
    column = f"mm_{offshore_name}"
    tables = [p[[*key, "swot_hs", column]].dropna().rename(columns={column: name})
              for name, p in pairs.items()]
    if len(tables) < 2:
        return pd.DataFrame()
    shared = tables[0]
    for t in tables[1:]:
        shared = shared.merge(t.drop(columns="swot_hs"), on=key)
    if shared.empty:
        return pd.DataFrame()
    hs_min = float(config()["hs_min"])
    rows = []
    for name in pairs:
        for subset, part in (("all", shared), (f"hs>={hs_min:g}", shared[shared["swot_hs"] >= hs_min])):
            rows.append({"set": name, "subset": subset, "cells": part["cell"].nunique(),
                         **_metrics(part["swot_hs"].to_numpy(), part[name].to_numpy())})
    return pd.DataFrame(rows)


def coverage() -> pd.DataFrame:
    """
    Per kept cell: KaRIn passes before and after the screen.

    Returns
    -------
    pandas.DataFrame
        :func:`cells` with ``passes`` (cell-passes with pixels),
        ``screened`` (removed by the nadir check), ``kept`` and ``reason``
        (``no pixels``: coast mask or out of every swath; ``screened``: more
        than ``max_screened`` of its passes fail the nadir check, a cell
        KaRIn reads persistently high (reefs, surf, land); ``few passes``:
        fewer than ``min_passes`` kept; empty when scored).
    """
    table = cells()
    swot = swot_cells()
    counts = swot.groupby("cell")["ok"].agg(passes="size", kept="sum")
    table = table.join(counts, on="cell")
    table[["passes", "kept"]] = table[["passes", "kept"]].fillna(0).astype(int)
    table["screened"] = table["passes"] - table["kept"]
    fraction = table["screened"] / table["passes"].where(table["passes"] > 0)
    cfg = config()
    table["reason"] = np.select(
        [table["passes"] == 0, fraction > float(cfg["max_screened"]), table["kept"] < int(cfg["min_passes"])],
        ["no pixels", "screened", "few passes"], default="",
    )
    return table


def _usable_cells() -> set[str]:
    """Cells not dropped as ``screened`` (:func:`coverage`)."""
    table = coverage()
    return set(table.loc[table["reason"] != "screened", "cell"])


def cells_geojson(table: pd.DataFrame) -> dict[str, Any]:
    """The cells of *table* (``i``, ``j`` and any columns) as GeoJSON polygons."""
    lon, lat = grid().corners(table["i"].to_numpy(), table["j"].to_numpy())
    features = []
    for k, row in enumerate(table.to_dict("records")):
        ring = [[float(x), float(y)] for x, y in zip(lon[k], lat[k])]
        props = {key: (None if isinstance(v, float) and not np.isfinite(v) else
                       v.item() if isinstance(v, np.generic) else v) for key, v in row.items()}
        features.append({"type": "Feature", "properties": props,
                         "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}})
    return {"type": "FeatureCollection", "features": features}


def save(
    pairs: Mapping[str, pd.DataFrame],
    *,
    n: int,
    ranking: pd.DataFrame | None = None,
) -> Path:
    """
    Write ``outputs/swot_validation/``.

    Files: ``cells.csv`` and ``cells.geojson`` (coverage per cell),
    ``settings.json`` (the ``swot`` block, MDA size, model), ``set_ranking.csv``
    and per set ``<set>/pairs.csv``, ``metrics_cells.csv``,
    ``metrics_groups.csv`` and, where the set has buoys, ``buoy_metrics.csv``.
    """
    out = output_dir()
    table = coverage()
    table.to_csv(out / "cells.csv", index=False)
    (out / "cells.geojson").write_text(json.dumps(cells_geojson(table)))
    (out / "settings.json").write_text(json.dumps(
        {**config(), "mda_n": int(n), "model": simulation_model()}, indent=1))
    if ranking is not None and not ranking.empty:
        ranking.to_csv(out / "set_ranking.csv", index=False)
    for name, table_ in pairs.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        table_.to_csv(folder / "pairs.csv", index=False)
        metrics_cells(table_).to_csv(folder / "metrics_cells.csv", index=False)
        metrics_groups(table_).to_csv(folder / "metrics_groups.csv", index=False)
        buoys = buoy_metrics(table_)
        if not buoys.empty:
            buoys.to_csv(folder / "buoy_metrics.csv", index=False)
    logger.info("SWOT validation saved to %s", out)
    return out
