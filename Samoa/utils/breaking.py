"""Breaking ceiling of the training cases as a formula of the local steepness
(notebook 09a, SnapWave only): the check of the Tp-band ceiling that caps the
reconstruction (:func:`utils.metamodel.depth_ceiling`). At a site, ``s`` and
Hs / h move together for a given Tp, so a ceiling falling with ``s`` is one
rising with Tp: where the fits match the bands, the bands hold.

Per training case and ``ok`` site: ``s = 2 pi Hs / (g Tp^2)`` and ``Hs / h``
with Hs, Tp at the site and ``h = mesh depth + case water level`` (cases with
``h <= 0.5 m`` do not count). A case breaks at a site where SnapWave's
breaking dissipation ``dw`` (``point_dw``, kept in the joined case files by
the 05 postprocess) exceeds :data:`DW_MIN`. Per site, a formula
of :data:`bluemath_tk.waves.hywaves.depth_cap.CEILING_FORMULAS` is fitted to
the upper envelope of its breaking points (:func:`fit`), with the lift that
holds every breaking point; the formula is evaluated with s clipped to the
steepness range of the site's breaking cases (flat outside it).

- :func:`breaking_points`, :func:`fit`, :func:`summary`, :func:`sensitivity`,
  :func:`band_ceiling_points` (the current Tp-band ceilings in the same
  axes), :func:`cap_by_tp` (the Hs / h each formula allows per Tp, next to the
  band ceiling), :func:`save` (``outputs/breaking/``),
  :func:`save_band_ceilings` (the Tp-band ceilings themselves, published to the
  portal), plots.

Method: :mod:`bluemath_tk.waves.hywaves.depth_cap`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from bluemath_tk.waves.hywaves import depth_cap as hwc

from utils import metamodel as mm
from utils.config import resolve, simulation_model
from utils.geometry import site_meta


#: SnapWave breaking dissipation (W/m²) above which a case breaks at a site.
DW_MIN = 1.0
#: Sites with fewer breaking cases get no fit.
MIN_POINTS = 20
#: Representative Tp (s) of each band of the current ceiling (:data:`~bluemath_tk.waves.hywaves.depth_cap.TP_BANDS`).
BAND_TP = (6.0, 8.0, 10.0, 12.0, 14.0)


def output_dir() -> Path:
    """``outputs/breaking/``."""
    return resolve("outputs/breaking")


def breaking_points(goals: Sequence[str | int] | None = None) -> xr.Dataset:
    """
    Every training case of every goal at the ``ok`` sites: ``s``, ``y`` (Hs / h),
    ``dw``, ``tp`` and ``hs``, on ``(point, sites)`` (point = goal x case).

    ``s`` and ``y`` are NaN where no energy reaches the site or ``h <= 0.5 m``.

    Raises
    ------
    ValueError
        If the model is not SnapWave, or a case file has no ``dw`` (postprocessed
        before ``dw`` was kept: run the 05 postprocess again).
    """
    if simulation_model() != "snapwave":
        raise ValueError("The breaking dissipation dw comes from SnapWave cases only")
    meta = site_meta()
    ids = meta["sites"].values.astype(str)
    parts = []
    for goal in mm._goals(goals):
        cases = mm.load_cases_goal(goal, apply_site_filter=False).sel(sites=ids)
        if "dw" not in cases:
            raise ValueError(f"{mm.cases_path(goal)} has no dw: run the 05 postprocess again")
        dw = cases["dw"].transpose("case_num", "sites")
        depth = meta["site_mesh_depth"].values[None, :] + cases["wl_forcing"].values[:, None]
        hs = cases["hs"].transpose("case_num", "sites").values
        tp = cases["tp"].transpose("case_num", "sites").values
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.where(depth > hwc.MIN_DEPTH, hs / depth, np.nan)
        s = np.where(np.isfinite(y), hwc.steepness(hs, tp), np.nan)
        parts.append(xr.Dataset(
            {"s": (("point", "sites"), s), "y": (("point", "sites"), y), "dw": (("point", "sites"), dw.values),
             "hs": (("point", "sites"), hs), "tp": (("point", "sites"), tp),
             "goal": ("point", np.full(len(hs), str(goal))), "case_num": ("point", cases["case_num"].values)},
        ))
    return xr.concat(parts, "point").assign_coords(meta.coords)


def fit(
    points: xr.Dataset, formula: str = "tanh", dw_min: float = DW_MIN, min_points: int = MIN_POINTS
) -> pd.DataFrame:
    """
    Per site, *formula* fitted to the envelope of the cases with ``dw > dw_min``
    (:func:`bluemath_tk.waves.hywaves.depth_cap.fit_ceilings`).

    Returns
    -------
    pandas.DataFrame
        Indexed by site: ``label``, ``mesh_depth``, ``n`` (breaking cases), the
        formula's parameters, ``lift``, ``y_max`` (highest breaking Hs / h) and
        ``s_min``, ``s_max`` (steepness range of the breaking cases).
    """
    f = hwc.ceiling_formula(formula)
    breaking = (points["dw"].values > dw_min) & np.isfinite(points["y"].values)
    params, lift, n = hwc.fit_ceilings(points["s"].values, points["y"].values, breaking, f, min_points)
    y = np.where(breaking, points["y"].values, -np.inf)
    s = points["s"].values
    some = n > 0
    y_max = np.where(some, y.max(axis=0), np.nan)
    s_min = np.where(some, np.where(breaking, s, np.inf).min(axis=0), np.nan)
    s_max = np.where(some, np.where(breaking, s, -np.inf).max(axis=0), np.nan)
    table = pd.DataFrame(params, columns=list(f.params), index=pd.Index(points["sites"].values.astype(str), name="site"))
    table.insert(0, "n", n)
    table.insert(0, "mesh_depth", points["site_mesh_depth"].values)
    table.insert(0, "label", points["site_label"].values.astype(str))
    table["lift"] = lift
    table["y_max"] = y_max
    table["s_min"] = s_min
    table["s_max"] = s_max
    return table.assign(formula=f.name, dw_min=dw_min)


def ceiling_at(fits: pd.DataFrame, s: float | np.ndarray, lifted: bool = False) -> np.ndarray:
    """
    Fitted Hs / h ceiling of every site of *fits* at steepness *s*, clipped to
    the site's ``s_min``-``s_max`` (``+ lift`` if *lifted*); ``(len(s), site)``.
    """
    f = hwc.ceiling_formula(fits["formula"].iloc[0])
    s = np.clip(np.asarray(s, float)[..., None], fits["s_min"].to_numpy(), fits["s_max"].to_numpy())
    values = f(s, *[fits[p].to_numpy() for p in f.params])
    return values + fits["lift"].to_numpy() if lifted else values


def labels(fits: pd.DataFrame) -> list[str]:
    """Site groups (``label``) with at least one fitted site, shallowest (median mesh depth) first."""
    fitted = fits.dropna(subset=["lift"])
    return fitted.groupby("label")["mesh_depth"].median().sort_values().index.tolist()


def summary(fits: pd.DataFrame, s: Sequence[float] = (0.005, 0.01, 0.02, 0.03, 0.04)) -> pd.DataFrame:
    """Per site group: sites, sites with a fit, median breaking cases, lift and median ceiling at each *s*."""
    rows = []
    for label, group in fits.groupby("label"):
        fitted = group.dropna(subset=["lift"])
        row = {"label": label, "sites": len(group), "fitted": len(fitted), "n_median": group["n"].median(),
               "lift_median": fitted["lift"].median(), "lift_p90": fitted["lift"].quantile(0.9)}
        if len(fitted):
            values = ceiling_at(fitted, np.asarray(s))
            row |= {f"s={v:g}": float(np.nanmedian(values[i])) for i, v in enumerate(s)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("label").round(3)


def sensitivity(points: xr.Dataset, thresholds: Sequence[float] = (0.5, 1.0, 10.0), formula: str = "tanh") -> pd.DataFrame:
    """:func:`summary` for several ``dw_min``, stacked (the threshold should barely move the ceiling)."""
    return pd.concat({t: summary(fit(points, formula, t)) for t in thresholds}, names=["dw_min"])


def band_ceiling_points(sites: Sequence[str]) -> pd.DataFrame:
    """
    The current Tp-band ceilings (:func:`utils.metamodel.depth_ceiling`) of
    *sites* in the axes of the fit: per band, ``y`` = the ceiling and ``s`` the
    steepness of ``Hs = y x mesh depth`` at the band's :data:`BAND_TP`.
    """
    ceiling = mm.depth_ceiling().sel(sites=list(sites))
    depth = site_meta(sites)["site_mesh_depth"].values
    rows = []
    for b, tp in enumerate(BAND_TP):
        y = ceiling.isel(tp_band=b).values
        rows.append(pd.DataFrame({"site": list(sites), "band": b, "tp": tp, "y": y,
                                  "s": hwc.steepness(y * depth, tp)}))
    return pd.concat(rows, ignore_index=True)


def cap_by_tp(fits: pd.DataFrame, tp: Sequence[float] = BAND_TP, lifted: bool = True) -> pd.DataFrame:
    """
    Hs / h the fitted ceiling allows at each site for each *tp*, at the mesh
    depth (water level 0): :func:`bluemath_tk.waves.hywaves.depth_cap.solve_ceiling_cap`
    with s clipped to the site's range. ``(site, tp)``; NaN without a fit.
    """
    f = hwc.ceiling_formula(fits["formula"].iloc[0])
    depth = fits["mesh_depth"].to_numpy()[:, None]
    tp = np.asarray(tp, float)[None, :]
    params = fits[list(f.params)].to_numpy()[:, None, :]
    lift = (fits["lift"].to_numpy() if lifted else np.zeros(len(fits)))[:, None]
    s_range = (fits["s_min"].to_numpy()[:, None], fits["s_max"].to_numpy()[:, None])
    hs = hwc.solve_ceiling_cap(depth, tp, params, f, lift, s_range)
    return pd.DataFrame(hs / depth, index=fits.index, columns=pd.Index(tp[0], name="tp"))


def band_by_tp(sites: Sequence[str], tp: Sequence[float] = BAND_TP) -> pd.DataFrame:
    """The current Tp-band ceiling (Hs / h) of *sites* at each *tp*: ``(site, tp)``."""
    ceiling = mm.depth_ceiling().sel(sites=list(sites))
    band = hwc.tp_band(np.asarray(tp, float))
    return pd.DataFrame(ceiling.values[band].T, index=pd.Index(list(sites), name="site"),
                        columns=pd.Index(np.asarray(tp, float), name="tp"))


def compare_caps(fits: dict[str, pd.DataFrame], tp: Sequence[float] = BAND_TP) -> pd.DataFrame:
    """
    Per site group and Tp, the median Hs / h of the current band ceiling and of
    each formula (lifted), and the median ratio formula / band, over the sites
    every formula fits.
    """
    first = next(iter(fits.values()))
    fitted = first.index[np.all([t["lift"].notna().to_numpy() for t in fits.values()], axis=0)]
    band = band_by_tp(fitted, tp)
    caps = {name: cap_by_tp(t.loc[fitted], tp) for name, t in fits.items()}
    site_groups = first.loc[fitted, "label"]
    rows = []
    for label in site_groups.unique():
        idx = site_groups.index[site_groups == label]
        for t in np.asarray(tp, float):
            row = {"label": label, "tp": t, "sites": len(idx), "band": band.loc[idx, t].median()}
            for name, cap in caps.items():
                row[name] = cap.loc[idx, t].median()
                row[f"{name}/band"] = (cap.loc[idx, t] / band.loc[idx, t]).median()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["label", "tp"]).round(3)


def save(fits: pd.DataFrame) -> Path:
    """``outputs/breaking/ceiling_{formula}.csv`` and ``settings.json``; returns the csv path."""
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    formula = fits["formula"].iloc[0]
    path = out / f"ceiling_{formula}.csv"
    fits.to_csv(path)
    settings = {"dw_min": float(fits["dw_min"].iloc[0]), "min_points": MIN_POINTS,
                "envelope_bins": hwc.ENVELOPE_BINS, "model": simulation_model(),
                "formulas": sorted({*json.loads((out / "settings.json").read_text()).get("formulas", []), formula})
                if (out / "settings.json").exists() else [formula]}
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    return path


def band_ceilings() -> pd.DataFrame:
    """
    The Tp-band ceilings that cap the reconstruction
    (:func:`utils.metamodel.depth_ceiling`), one row per ``ok`` site and band:
    ``site``, ``source``, ``group`` (site label), ``mesh_depth``, ``tp_min``,
    ``tp_max`` (band edges, s; open ends 0 and inf) and ``ceiling`` (Hs / h).
    """
    ceiling = mm.depth_ceiling()
    sites = ceiling["sites"].values.astype(str)
    meta = site_meta(list(sites))
    edges = (0.0, *hwc.TP_BANDS, np.inf)
    frames = [
        pd.DataFrame({
            "site": sites,
            "source": meta["site_source"].values.astype(str),
            "group": meta["site_label"].values.astype(str),
            "mesh_depth": meta["site_mesh_depth"].values,
            "tp_min": edges[b],
            "tp_max": edges[b + 1],
            "ceiling": ceiling.isel(tp_band=b).values,
        })
        for b in range(len(edges) - 1)
    ]
    return pd.concat(frames, ignore_index=True)


def band_ceiling_summary(ceilings: pd.DataFrame) -> pd.DataFrame:
    """Per site group and Tp band of :func:`band_ceilings`: sites with a ceiling, mean, p10, median and p90."""
    grouped = ceilings.dropna(subset=["ceiling"]).groupby(["source", "group", "tp_min", "tp_max"], sort=True)["ceiling"]
    return pd.DataFrame({
        "n_sites": grouped.size(),
        "mean": grouped.mean(),
        "p10": grouped.quantile(0.1),
        "median": grouped.median(),
        "p90": grouped.quantile(0.9),
    }).round(4).reset_index()


def save_band_ceilings() -> Path:
    """
    ``outputs/breaking/band_ceiling.csv`` (:func:`band_ceilings`) and
    ``band_ceiling_summary.csv`` (:func:`band_ceiling_summary`, what
    ``hywaves publish`` puts in ``portal/depth_cap/``); returns the summary path.
    """
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    ceilings = band_ceilings()
    ceilings.to_csv(out / "band_ceiling.csv", index=False)
    path = out / "band_ceiling_summary.csv"
    band_ceiling_summary(ceilings).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_groups(
    points: xr.Dataset, fits: pd.DataFrame, dw_min: float = DW_MIN, groups: Sequence[str] | None = None
):
    """Per site group (default :func:`labels`): breaking points (density) and the median, p10 and p90 of the fitted curves."""
    groups = labels(fits) if groups is None else list(groups)
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.2), squeeze=False)
    site_labels = points["site_label"].values.astype(str)
    for ax, label in zip(axes[0], groups):
        cols = np.flatnonzero(site_labels == label)
        m = (points["dw"].values[:, cols] > dw_min) & np.isfinite(points["y"].values[:, cols])
        s, y = points["s"].values[:, cols][m], points["y"].values[:, cols][m]
        if s.size:
            ax.hexbin(s, y, bins="log", gridsize=70, cmap="Greys", mincnt=1)
            grid = np.linspace(np.nanpercentile(s, 1), np.nanpercentile(s, 99), 60)
            fitted = fits[(fits["label"] == label)].dropna(subset=["lift"])
            if len(fitted):
                values = ceiling_at(fitted, grid)
                lo, mid, hi = np.nanpercentile(values, [10, 50, 90], axis=1)
                ax.fill_between(grid, lo, hi, color="tab:red", alpha=0.25, lw=0, label="fits p10-p90")
                ax.plot(grid, mid, color="tab:red", lw=2, label=f"median fit ({fitted['formula'].iloc[0]})")
        ax.set(title=f"{label}: {m.sum()} breaking points, {(fits['label'] == label).sum()} sites",
               xlabel="s = 2π Hs / (g Tp²) at the site", ylabel="Hs / h")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_sites(points: xr.Dataset, fits: dict[str, pd.DataFrame], sites: Sequence[str], dw_min: float = DW_MIN):
    """
    Per site: the cases (breaking ones coloured by Tp), each formula of *fits*
    (name -> :func:`fit` table) with its lifted curve dashed, and the current
    Tp-band ceilings (squares).
    """
    fig, axes = plt.subplots(1, len(sites), figsize=(5 * len(sites), 4.2), squeeze=False)
    ids = list(points["sites"].values.astype(str))
    bands = band_ceiling_points(sites)
    for ax, site in zip(axes[0], sites):
        k = ids.index(site)
        s, y, dw, tp = (points[v].values[:, k] for v in ("s", "y", "dw", "tp"))
        brk = (dw > dw_min) & np.isfinite(y)
        ax.scatter(s[~brk], y[~brk], s=3, c="0.8", label=f"dw <= {dw_min:g}")
        sc = ax.scatter(s[brk], y[brk], s=6, c=tp[brk], cmap="plasma", label="breaking")
        grid = np.linspace(0.0, np.nanmax(s) if np.isfinite(s).any() else 0.05, 80)
        for (name, table), color in zip(fits.items(), ("tab:red", "tab:blue", "tab:green", "tab:orange")):
            row = table.loc[[site]]
            if np.isfinite(row["lift"].iloc[0]):
                ax.plot(grid, ceiling_at(row, grid)[:, 0], color=color, lw=2, label=name)
                ax.plot(grid, ceiling_at(row, grid, lifted=True)[:, 0], color=color, lw=1, ls="--")
        b = bands[bands["site"] == site]
        ax.scatter(b["s"], b["y"], marker="s", s=40, facecolor="none", edgecolor="k", label="Tp-band ceiling")
        n = int(brk.sum())
        ax.set(title=f"{site} ({n} breaking)", xlabel="s at the site", ylabel="Hs / h")
        ax.legend(fontsize=7, loc="lower right")
        fig.colorbar(sc, ax=ax, label="Tp (s)")
    fig.tight_layout()
    return fig


def plot_map(fits: pd.DataFrame, s: float = 0.02, lifted: bool = True):
    """Map of the ceiling at steepness *s* (sites without a fit in grey)."""
    meta = site_meta(fits.index)
    lon, lat = meta["site_longitude"].values, meta["site_latitude"].values
    values = ceiling_at(fits, s, lifted)
    fig, ax = plt.subplots(figsize=(10, 6))
    none = ~np.isfinite(values)
    ax.scatter(lon[none], lat[none], s=2, c="0.8", label="no fit")
    sc = ax.scatter(lon[~none], lat[~none], s=4, c=values[~none], cmap="viridis")
    fig.colorbar(sc, ax=ax, label=f"Hs / h ceiling at s = {s:g}" + (" (+ lift)" if lifted else ""))
    ax.set(xlabel="longitude", ylabel="latitude", aspect=1 / np.cos(np.deg2rad(np.nanmean(lat))))
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_caps_by_tp(fits: dict[str, pd.DataFrame], sites: Sequence[str], tp: Sequence[float] | None = None):
    """Per site: the Hs / h each formula allows (lifted) and the current band ceiling, against Tp."""
    tp = np.linspace(5.0, 16.0, 45) if tp is None else np.asarray(tp, float)
    band = band_by_tp(sites, tp)
    fig, axes = plt.subplots(1, len(sites), figsize=(4.5 * len(sites), 3.6), squeeze=False)
    for ax, site in zip(axes[0], sites):
        ax.step(tp, band.loc[site], where="mid", color="k", lw=1.5, label="Tp-band ceiling")
        for (name, table), color in zip(fits.items(), ("tab:red", "tab:blue", "tab:green", "tab:orange")):
            ax.plot(tp, cap_by_tp(table.loc[[site]], tp).iloc[0], color=color, lw=2, label=f"{name} + lift")
        ax.set(title=site, xlabel="Tp (s)", ylabel="Hs / h allowed (wl = 0)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
