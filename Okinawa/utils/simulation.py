"""Numerical cases of a HyGloW case: LHS sampling and the wrapper setup.

The cases run with SnapWave or SWAN (``simulations.model``); their wrappers
(case building, templates rendering, SLURM arrays, postprocessing) live in
:mod:`bluemath_tk.wrappers.snapwave` and :mod:`bluemath_tk.wrappers.swan`.
Both write the same per-goal output (``output_sites_{goal}.nc`` on
``(case_num, sites)``), so everything downstream is model-agnostic. This
module turns the case JSON into their inputs:

- :func:`generate_cases` — Latin Hypercube per goal within its sector
  (``simulations.bounds``, ``num_samples_per_goal``), keeping plausible sea
  states (``simulations.max_steepness``), on top of the cases already built
  (:func:`save_cases`, :func:`saved_cases`: ``cases.csv`` in the cases folder);
- :func:`templates_dir`, :func:`cases_dir` (:func:`dynamic_run`), :func:`grid_file`,
  :func:`slurm_kwargs` — the ``simulations.<model>`` block;
- :class:`HyWavesWrapperSetup` — goals as boundary nodes (goal id = 1-based
  ``active_node``), the model boundary (SnapWave's open-boundary enclosure or SWAN's
  open boundary from the grid), the output sites labelled with the case site
  metadata (``sites``, ``site_source``, ...), and the model's wrappers.

Typical use (``05_Metamodel_Cases_Generation.ipynb``)::

    cases, new = sim.generate_cases(goals)
    wrapper = sim.HyWavesWrapperSetup.from_case(goals).metamodel_wrapper(cases)
    wrapper.build_cases(cases_to_build=new, ...)
    sim.save_cases(cases, goals)
    wrapper.run_cases_slurm(cases_to_run=new, **sim.slurm_kwargs())
    wrapper.postprocess_cases()  # every case
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from bluemath_tk.datamining.lhs import LHS
from bluemath_tk.topo_bathy.mesh import open_boundary_nodes
from bluemath_tk.waves.steepness import filter_by_steepness
from bluemath_tk.wrappers.snapwave import (
    BOUNDARY_VARS,
    MAX_SPREAD,
    SnapWaveDynamicModelWrapper,
    SnapWaveMetaModelWrapper,
    boundary_time_series,
    open_boundary_enclosure,
)
from bluemath_tk.wrappers.swan.swan_utils import read_adcirc_grid, swan_boundary_side
from bluemath_tk.wrappers.swan.swan_wrapper import (
    SwanDynamicModelWrapper,
    SwanMetaModelWrapper,
)
from matplotlib.figure import Figure
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from utils import viz
from utils.config import (
    PATHS,
    SIMULATIONS,
    display_title,
    goals_for_snapwave,
    load_goals,
    model_config,
    open_water_level,
    resolve,
    simulation_model,
)
from utils.geometry import SITE_COORDS, min_depth, model_grid, output_sites

#: Metamodel LHS parameters, stored as ``{name}_forcing`` on postprocessed output.
FORCING_VARS = ("hs", "tp", "dir", "spr", "wl")

#: Wrapper classes per model and kind of case.
WRAPPERS = {
    "snapwave": {
        "metamodel": SnapWaveMetaModelWrapper,
        "dynamic": SnapWaveDynamicModelWrapper,
    },
    "swan": {"metamodel": SwanMetaModelWrapper, "dynamic": SwanDynamicModelWrapper},
}

CASE_KINDS = ("metamodel", "dynamic")


#: The metamodel case table (one row per case, in ``case_num`` order) and its sampling
#: record, in the metamodel cases folder (:func:`save_cases`).
CASES_TABLE = "cases.csv"
CASES_RECORD = "cases.json"


def _sampling_settings(goals: Mapping[str, Mapping]) -> dict[str, Any]:
    """What the LHS samples depend on, besides their number."""
    return {
        "model": SIMULATIONS["model"],
        "bounds": {k: [float(x) for x in v] for k, v in SIMULATIONS["bounds"].items()},
        "max_steepness": float(SIMULATIONS["max_steepness"]),
        "angles": {str(g): [float(x) for x in goal["angles"]] for g, goal in goals.items()},
    }


def _lhs_cases(goal_id: str, angles: list[float], n: int) -> pd.DataFrame:
    """*n* LHS samples of one goal, the plausible ones (``max_steepness``)."""
    names = list(FORCING_VARS)
    sampled = {**SIMULATIONS["bounds"], "dir": angles}
    lhs_df = LHS(num_dimensions=len(names)).generate(
        dimensions_names=names,
        lower_bounds=[sampled[v][0] for v in names],
        upper_bounds=[sampled[v][1] for v in names],
        num_samples=n,
    )
    lhs_df["dir"] = np.mod(lhs_df["dir"], 360.0)
    lhs_df = filter_by_steepness(lhs_df, SIMULATIONS["max_steepness"]).reset_index(drop=True)
    lhs_df.insert(0, "active_node", int(goal_id))
    lhs_df.insert(0, "goal", int(goal_id))
    return lhs_df


def saved_cases() -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """The case table and sampling record of the built metamodel cases (:func:`save_cases`), or ``(None, None)``."""
    folder = cases_dir("metamodel")
    table, record = folder / CASES_TABLE, folder / CASES_RECORD
    if not (table.exists() and record.exists()):
        return None, None
    return pd.read_csv(table), json.loads(record.read_text())


def save_cases(cases: pd.DataFrame, goals: Mapping[str, Mapping]) -> Path:
    """Write the case table and its sampling record into the metamodel cases folder (after building them)."""
    folder = cases_dir("metamodel")
    folder.mkdir(parents=True, exist_ok=True)
    cases.to_csv(folder / CASES_TABLE, index=False)
    record = {"num_samples_per_goal": int(SIMULATIONS["num_samples_per_goal"]), **_sampling_settings(goals)}
    (folder / CASES_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return folder / CASES_TABLE


def generate_cases(goals: Mapping[str, Mapping]) -> tuple[pd.DataFrame, list[int]]:
    """The metamodel case table and the rows still to build and run.

    Each goal gets ``num_samples_per_goal`` Latin Hypercube samples of ``hs``,
    ``tp``, ``dir``, ``spr`` and ``wl`` within ``simulations.bounds``; samples
    steeper than ``simulations.max_steepness`` (``hs / L0``, see
    :func:`bluemath_tk.waves.steepness.filter_by_steepness`) are dropped, so
    each goal keeps fewer cases than requested. SnapWave cases need
    ``bounds.spr`` up to :data:`bluemath_tk.wrappers.snapwave.MAX_SPREAD` at most.

    Cases already built (:func:`saved_cases`) are kept, row for row: raising
    ``num_samples_per_goal`` draws only the samples each goal lacks (a second
    LHS on the same bounds) and appends them, so the existing case folders
    (numbered by row) keep their numbers and outputs.

    Offshore wave direction ``dir`` is sampled in nautical degrees (wave-from,
    clockwise from North) within each goal's ``angles`` sector. Bounds are
    stored as ``[left, right]`` with ``left < right``; negative ``left`` values
    denote sectors that cross North (see :mod:`bluemath_tk.core.operations`).

    Parameters
    ----------
    goals
        Goals mapping from :func:`utils.config.load_goals`.

    Raises
    ------
    ValueError
        If ``bounds.spr`` goes beyond what SnapWave can take, or the saved
        cases were drawn with other bounds, steepness, model or goal sectors,
        or with more samples than asked (start a new cases folder).

    Returns
    -------
    cases, new
        Columns ``goal`` (int), ``active_node``, ``hs``, ``tp``, ``dir``,
        ``spr``, ``wl`` (and the saved ``save_map``), one row per case (the
        built ones first); the row numbers of the new cases. ``active_node``
        (= goal id) is the 1-based boundary node where ``hs`` is applied.
        ``dir`` is in ``[0, 360)``.
    """
    bounds = SIMULATIONS["bounds"]
    if SIMULATIONS["model"] == "snapwave" and bounds["spr"][1] > MAX_SPREAD:
        raise ValueError(
            f"simulations.bounds.spr reaches {bounds['spr'][1]} deg: SnapWave takes at most "
            f"{MAX_SPREAD} (bluemath_tk.wrappers.snapwave.MAX_SPREAD)"
        )
    n = int(SIMULATIONS["num_samples_per_goal"])
    saved, record = saved_cases()
    drawn = 0
    if saved is not None:
        settings = _sampling_settings(goals)
        changed = [k for k in settings if record.get(k) != settings[k]]
        if changed:
            raise ValueError(
                f"the cases in {cases_dir('metamodel')} were drawn with other {', '.join(changed)}: "
                "start a new cases folder"
            )
        drawn = int(record["num_samples_per_goal"])
        if n < drawn:
            raise ValueError(f"{drawn} samples per goal already drawn, num_samples_per_goal is {n}")
    frames = [_lhs_cases(g, goal["angles"], n - drawn) for g, goal in goals.items()] if n > drawn else []
    new = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["goal", "active_node", *FORCING_VARS])
    if saved is None:
        return new, list(range(len(new)))
    cases = pd.concat([saved, new], ignore_index=True)
    return cases, list(range(len(saved), len(cases)))


#: Output-points file written into every case (SnapWave ``obsfile``, SWAN ``POINTS``).
SITES_FILENAME = "output_sites.txt"


def _check_kind(kind: str) -> str:
    if kind not in CASE_KINDS:
        raise ValueError(f"kind must be one of {CASE_KINDS}, got {kind!r}")
    return kind


def templates_dir(kind: str, model: str | None = None) -> str:
    """
    Templates folder of the model for ``"metamodel"`` or ``"dynamic"`` cases.

    From ``simulations.<model>.metamodel_templates`` / ``dynamic_templates``.
    SnapWave templates receive the context of
    :class:`bluemath_tk.wrappers.snapwave.SnapWaveModelWrapper` (``n_nodes``,
    ``active_node``, ``hs_nodes``, ...); SWAN's ``INPUT`` the context of
    :class:`bluemath_tk.wrappers.swan.swan_wrapper.SwanBoundaryModelWrapper`
    (``boundary_side``, ``boundary_par``, ``points_file``, ...).

    Parameters
    ----------
    kind
        ``"metamodel"`` or ``"dynamic"``.
    model
        Model name; default ``simulations.model``.

    Returns
    -------
    str
        Templates folder.
    """
    return str(resolve(model_config(model)[f"{_check_kind(kind)}_templates"]))


def dynamic_run(offshore: str, wind: bool) -> str:
    """
    Suffix of a dynamic run: its offshore source and whether wind forces it.

    Parameters
    ----------
    offshore
        ``offshore_waves`` entry name (e.g. ``"WHACS_cal"``).
    wind
        Whether the cases are forced by wind.

    Returns
    -------
    str
        E.g. ``"WHACS_cal_wind-off"``.
    """
    return f"{offshore}_wind-{'on' if wind else 'off'}"


def cases_dir(
    kind: str,
    model: str | None = None,
    *,
    offshore: str | None = None,
    wind: bool | None = None,
) -> Path:
    """
    Cases folder of the model (``simulations.<model>.metamodel_cases`` / ``dynamic_cases``).

    Dynamic runs keep one folder per forcing: ``dynamic_cases`` + ``_`` +
    :func:`dynamic_run` (e.g. ``SnapWave_CASES_Dynamic_WHACS_cal_wind-off``);
    their years share it (case folders and ``Dynamic_Cases_{period}.nc`` are
    named by time).

    Parameters
    ----------
    kind
        ``"metamodel"`` or ``"dynamic"``.
    model
        Model name; default ``simulations.model``.
    offshore, wind
        Dynamic only (required): offshore source and wind forcing of the run.

    Returns
    -------
    Path
        Cases folder.
    """
    folder = resolve(model_config(model)[f"{_check_kind(kind)}_cases"])
    if kind == "metamodel":
        if offshore is not None or wind is not None:
            raise ValueError("offshore and wind only apply to dynamic cases")
        return folder
    if offshore is None or wind is None:
        raise ValueError("dynamic cases need offshore and wind")
    return folder.with_name(f"{folder.name}_{dynamic_run(offshore, wind)}")


def saved_map_hours(cases: str | Path) -> pd.DatetimeIndex:
    """Hours of a dynamic run whose case kept its map (``save_map``: ``output_map.nc`` or ``.mat``), sorted."""
    hours = {pd.Timestamp(p.parent.name.replace(" ", "T")) for p in Path(cases).glob("*/output_map.*")}
    return pd.DatetimeIndex(sorted(hours))


def load_storm_map(case_dir: str | Path) -> xr.Dataset:
    """
    Map of one dynamic case on ``node``: SnapWave ``output_map.nc`` (``hs``, ``tp``) or SWAN
    ``output_map.mat`` (``hs``, ``tp``, ``dir``, ``spr``; dry nodes NaN).

    Both models run on the same mesh, so the nodes match.
    """
    case_dir = Path(case_dir)
    if (case_dir / "output_map.mat").is_file():
        from bluemath_tk.wrappers.swan.swan_utils import read_swan_map

        ds = read_swan_map(str(case_dir / "output_map.mat"))
        return ds[["hs", "tp", "dir", "spr"]].where(ds["depth"].notnull())
    with xr.open_dataset(case_dir / "output_map.nc") as ds:
        mapped = ds[["hm0", "tp"]].isel(time=0).load()
    node = mapped["hm0"].dims[-1]
    return mapped.rename({"hm0": "hs", node: "node"}).reset_coords(drop=True)


def wind_only_cases_dir(model: str | None = None) -> Path:
    """
    Cases folder of the wind-only dynamic run: ``dynamic_cases`` + ``_wind-only``.

    Parameters
    ----------
    model
        Model name; default ``simulations.model``.

    Returns
    -------
    Path
        Cases folder (e.g. ``SnapWave_CASES_Dynamic_wind-only``).
    """
    folder = resolve(model_config(model)["dynamic_cases"])
    return folder.with_name(f"{folder.name}_wind-only")


def grid_file(model: str | None = None) -> Path:
    """
    Computational grid of the model (``simulations.<model>.grid_file``).

    SnapWave reads a UGRID NetCDF mesh (``gridfile``); SWAN an ADCIRC grid
    with counterclockwise triangles, linked as ``fort.14`` into each case.

    Parameters
    ----------
    model
        Model name; default ``simulations.model``.

    Returns
    -------
    Path
        Grid file.
    """
    return resolve(model_config(model)["grid_file"])


def slurm_kwargs(model: str | None = None, **overrides: Any) -> dict[str, Any]:
    """
    Keyword arguments for the wrapper's ``run_cases_slurm`` / ``write_slurm_array``.

    From ``simulations.<model>.slurm`` (e.g. ``cpus_per_task`` and ``mem`` for
    SnapWave, ``mem`` and ``extra_sbatch`` for SWAN, ``setup`` for the module
    lines), updated with *overrides*.

    Parameters
    ----------
    model
        Model name; default ``simulations.model``.
    **overrides
        Values replacing the configured ones (e.g. ``max_parallel=200``).

    Returns
    -------
    dict
        Keyword arguments.
    """
    return {**model_config(model).get("slurm", {}), **overrides}


def _forcing_name(kind: str) -> str | None:
    """``forcing.<kind>.name`` of the case JSON, if any."""
    from utils.config import FORCING

    return (FORCING.get(kind) or {}).get("name")


def dynamic_parameters(
    offshore: xr.Dataset, *, water_level: bool = True
) -> dict[str, list]:
    """
    Per-time-step boundary forcing of every goal, for the dynamic wrappers.

    Parameters
    ----------
    offshore
        Offshore hindcast at the goals on ``(time, goal)`` (``hs``, ``tp``,
        ``dir``, ``spr``), already selected on the period.
    water_level
        Add ``wl_nodes`` from ``forcing.water_level`` (0 where it has no
        value). False leaves the templates' water level at 0.

    Returns
    -------
    dict[str, list]
        ``tref`` and ``{var}_nodes`` lists (see
        :func:`bluemath_tk.wrappers.snapwave.boundary_time_series`).
    """
    forcing = offshore[list(BOUNDARY_VARS)]
    variables = BOUNDARY_VARS
    if water_level:
        wl = open_water_level().sel(goal=offshore["goal"].values)
        wl = wl.reindex(time=offshore["time"].values).load()
        missing = int(wl.isnull().any("goal").sum())
        if missing:
            logging.getLogger("hywaves.forcing").warning(
                "no water level for %d of %d time steps (set to 0)",
                missing,
                wl.sizes["time"],
            )
        forcing = forcing.assign(wl=wl.fillna(0.0).drop_vars(
            [c for c in wl.coords if c not in ("time", "goal")]
        ))
        variables = (*BOUNDARY_VARS, "wl")
    return boundary_time_series(forcing, node_dim="goal", variables=variables)


def wind_only_parameters(
    offshore: xr.Dataset, *, water_level: bool = True
) -> dict[str, list]:
    """
    :func:`dynamic_parameters` with no waves at the boundary (Hs 0 at every goal).

    With the wind field of :meth:`HyWavesWrapperSetup.dynamic_wrapper`, each case
    is the sea the local wind alone grows over the domain (and the water level);
    Tp, Dir and Spr of *offshore* only fill the boundary files. Run into
    :func:`wind_only_cases_dir`.

    Parameters
    ----------
    offshore
        Offshore hindcast at the goals on ``(time, goal)``, selected on the hours to run.
    water_level
        As :func:`dynamic_parameters`.

    Returns
    -------
    dict[str, list]
        ``tref`` and ``{var}_nodes`` lists, ``hs_nodes`` all 0.
    """
    return dynamic_parameters(
        offshore.assign(hs=xr.zeros_like(offshore["hs"])), water_level=water_level
    )


@dataclass
class HyWavesWrapperSetup:
    """Case geometry for the numerical cases: AoI, enclosure, goal nodes, output sites.

    The same geometry serves SnapWave and SWAN: goals are the boundary nodes
    (in goal-id order), the output sites the observation points. SnapWave
    also needs the enclosure (which mesh edge nodes are open boundary): a
    thin polygon around the mesh outline through the goals, out to where the
    lateral boundaries meet the coast
    (:func:`bluemath_tk.topo_bathy.mesh.open_boundary_nodes`), so the coast
    is never forced. With ``simulations.snapwave.coast_depth`` (m) the outline
    is followed from the goals to the coast instead (goals on the lateral
    boundaries, meshes built elsewhere). SWAN finds its open boundary in the
    grid file.
    """

    aoi_gdf: gpd.GeoDataFrame
    enclosure_polygon: Polygon | None
    goals_config: dict[str, dict[str, Any]]
    output_sites_df: pd.DataFrame
    model: str = "snapwave"
    mesh_file: str | None = None

    @classmethod
    def from_case(
        cls,
        goals: dict[str, dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        output_sites_df: pd.DataFrame | None = None,
    ) -> HyWavesWrapperSetup:
        """
        Build the setup from the case config (AoI, goals, mesh, output sites).

        Parameters
        ----------
        goals
            Goals mapping (default :func:`utils.config.load_goals`).
        model
            ``"snapwave"`` or ``"swan"`` (default ``simulations.model``).
        output_sites_df
            Output sites (default the saved table of the model, see
            :func:`utils.geometry.output_sites`).

        Returns
        -------
        HyWavesWrapperSetup
        """
        goals_config = goals_for_snapwave(goals or load_goals())
        ids = [int(k) for k in goals_config]
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(
                f"Goal ids must be 1..N in order (boundary node = goal); got {ids}"
            )
        model = simulation_model(model)
        if output_sites_df is None:
            output_sites_df = output_sites(model)
        enclosure = None
        if model == "snapwave":
            mesh = model_grid(model)
            goal_xy = np.array([[g["lon"], g["lat"]] for g in goals_config.values()])
            nodes = open_boundary_nodes(
                mesh, goal_xy, coast_depth=model_config(model).get("coast_depth")
            )
            enclosure = open_boundary_enclosure(np.column_stack([mesh.x[nodes], mesh.y[nodes]]))
        mesh_file = PATHS.get("mesh_file")
        return cls(
            aoi_gdf=gpd.read_file(resolve(PATHS["aoi_file"])),
            enclosure_polygon=enclosure,
            goals_config=goals_config,
            output_sites_df=output_sites_df.reset_index(drop=True),
            model=model,
            mesh_file=str(resolve(mesh_file)) if mesh_file else None,
        )

    @cached_property
    def model_boundary(self) -> tuple[BaseGeometry, str]:
        """Where the model is forced, and its label for the configuration maps.

        SnapWave: the enclosure polygon (mesh edge nodes inside it are open
        boundary). SWAN: the open boundary of the grid file, as SWAN walks it
        (``BOUNDSPEC SIDE``).
        """
        if self.model == "swan":
            side, _ = swan_boundary_side(read_adcirc_grid(str(grid_file(self.model))))
            return LineString(side), "SWAN open boundary (grid)"
        return self.enclosure_polygon, "SnapWave open boundary (enclosure)"

    @property
    def boundary_nodes(self) -> list[tuple[float, float]]:
        """Goal ``(lon, lat)`` in goal-id order — the boundary nodes."""
        return [(g["lon"], g["lat"]) for g in self.goals_config.values()]

    def wrapper_kwargs(self) -> dict[str, Any]:
        """Geometry and output-labelling arguments for the model's wrappers."""
        common = {
            "boundary_nodes": self.boundary_nodes,
            "output_points": self.output_sites_df,
            "point_dim": "sites",
            "point_coords": SITE_COORDS,
        }
        if self.model == "swan":
            return {
                **common,
                "grid_file": str(grid_file(self.model)),
                "points_filename": SITES_FILENAME,
                "table_filename": str(Path(SITES_FILENAME).with_suffix(".tab")),
            }
        return {
            **common,
            "enclosure_polygon": self.enclosure_polygon,
            "obs_filename": SITES_FILENAME,
            "his_filename": str(Path(SITES_FILENAME).with_suffix(".nc")),
        }

    def metamodel_kwargs(self) -> dict[str, Any]:
        """:meth:`wrapper_kwargs` plus metamodel output: forcing stored, one file per goal.

        Joined output is written as ``output_sites_{goal}.nc`` (read by
        :func:`utils.metamodel.cases_path`).
        """
        return {
            **self.wrapper_kwargs(),
            "store_parameters": FORCING_VARS,
            "split_by": "goal",
            "split_filename": Path(SITES_FILENAME).stem + "_{}.nc",
        }

    def fixed_parameters(self) -> dict[str, Any]:
        """Parameters shared by every case: ``min_depth`` and SnapWave's ``gridfile`` (SWAN links its grid)."""
        fixed: dict[str, Any] = {"min_depth": min_depth()}
        if self.model == "snapwave":
            fixed["gridfile"] = str(grid_file(self.model))
        return fixed

    def _wrapper(
        self,
        kind: str,
        parameters: pd.DataFrame | Mapping[str, list],
        output_dir: str | Path,
        templates: str | Path | None,
        **kwargs: Any,
    ) -> Any:
        if isinstance(parameters, pd.DataFrame):
            parameters = parameters.to_dict(orient="list")
        parameters = dict(parameters)
        geometry = (
            self.metamodel_kwargs() if kind == "metamodel" else self.wrapper_kwargs()
        )
        return WRAPPERS[self.model][kind](
            templates_dir=str(templates or templates_dir(kind, self.model)),
            metamodel_parameters=parameters,
            fixed_parameters=self.fixed_parameters(),
            output_dir=str(output_dir),
            **{**geometry, **kwargs},
        )

    def metamodel_wrapper(
        self,
        cases: pd.DataFrame | Mapping[str, list],
        *,
        output_dir: str | Path | None = None,
        templates: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        The model's metamodel wrapper for *cases* (e.g. :func:`generate_cases`).

        Parameters
        ----------
        cases
            One row (or list entry) per case: ``goal``, ``active_node``, ``hs``,
            ``tp``, ``dir``, ``spr``, ``wl`` (and optional ``save_map``: grid map output).
        output_dir, templates
            Override ``simulations.<model>.metamodel_cases`` / ``metamodel_templates``.
        **kwargs
            Further wrapper arguments (e.g. ``debug=False``).

        Returns
        -------
        SnapWaveMetaModelWrapper or SwanMetaModelWrapper
        """
        output_dir = output_dir or cases_dir("metamodel", self.model)
        return self._wrapper("metamodel", cases, output_dir, templates, **kwargs)

    def dynamic_wrapper(
        self,
        parameters: pd.DataFrame | Mapping[str, list],
        *,
        offshore: str | None = None,
        wind: xr.Dataset | None = None,
        output_dir: str | Path | None = None,
        templates: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        The model's dynamic wrapper: one case per time step, every goal forced.

        Parameters
        ----------
        parameters
            Per-case ``tref`` and per-node ``hs_nodes``, ``tp_nodes``, ... (see
            :func:`dynamic_parameters`); optional uniform ``u10`` / ``u10dir``.
        offshore
            ``offshore_waves`` entry that forces the boundary; with *wind* it
            names the cases folder (:func:`cases_dir`). Required without *output_dir*.
        wind
            Wind field at each case time (:func:`utils.config.open_wind`); None
            runs without it.
        output_dir, templates
            Override the run's cases folder /
            ``simulations.<model>.dynamic_templates``.
        **kwargs
            Further wrapper arguments. SWAN also writes 2D spectra at the buoys.

        Returns
        -------
        SnapWaveDynamicModelWrapper or SwanDynamicModelWrapper
        """
        if self.model == "swan":
            buoys = self.output_sites_df[self.output_sites_df["source"] == "buoy"]
            kwargs = {"spectra_points": buoys, **kwargs}
        output_dir = output_dir or cases_dir(
            "dynamic", self.model, offshore=offshore, wind=wind is not None
        )
        return self._wrapper(
            "dynamic", parameters, output_dir, templates, wind=wind, **kwargs
        )

    # ------------------------------------------------------------------
    # Pre-run diagnostics (HyGloW goal/sector plots, utils.viz)
    # ------------------------------------------------------------------

    def _plot_common(self, **kwargs: Any) -> dict[str, Any]:
        boundary, label = self.model_boundary
        return {
            "model_boundary": boundary,
            "model_boundary_label": label,
            "goals_config": self.goals_config,
            "output_sites_df": self.output_sites_df,
            **kwargs,
        }

    def plot_metamodel_configuration(self, cases_df: pd.DataFrame, **kwargs: Any) -> Figure:
        """Metamodel pre-run diagnostic (see :func:`utils.viz.plot_metamodel_configuration`)."""
        return viz.plot_metamodel_configuration(
            **self._plot_common(
                cases_df=cases_df,
                bounds=SIMULATIONS.get("bounds"),
                num_samples_per_goal=SIMULATIONS.get("num_samples_per_goal"),
                max_steepness=SIMULATIONS.get("max_steepness"),
                mesh_file=str(grid_file(self.model)),
                title=f"Metamodel pre-run diagnostic ({self.model})",
                **kwargs,
            )
        )

    def plot_dynamic_configuration(
        self,
        offshore: xr.Dataset,
        *,
        offshore_name: str | None = None,
        save_map: list[bool] | None = None,
        wind: xr.Dataset | None = None,
        water_level: xr.DataArray | None = None,
        **kwargs: Any,
    ) -> Figure:
        """Dynamic pre-run diagnostic (see :func:`utils.viz.plot_dynamic_configuration`).

        *wind* and *water_level* (as given to the cases) add their coverage
        and ranges to the summary; see :meth:`plot_dynamic_forcing` for maps.
        """
        return viz.plot_dynamic_configuration(
            **self._plot_common(
                offshore=offshore,
                offshore_name=offshore_name,
                mesh_file=str(grid_file(self.model)),
                title=f"Dynamic pre-run diagnostic ({self.model})",
                maps_to_save=int(sum(save_map)) if save_map else None,
                wind=wind,
                water_level=water_level,
                wind_name=_forcing_name("wind"),
                water_level_name=_forcing_name("water_level"),
                **kwargs,
            )
        )

    def plot_dynamic_forcing(
        self,
        offshore: xr.Dataset,
        *,
        wind: xr.Dataset | None = None,
        water_level: xr.DataArray | None = None,
    ) -> Figure:
        """Wind and water level of the dynamic cases (see
        :func:`bluemath_tk.waves.hywaves.plots.plot_dynamic_forcing`)."""
        from bluemath_tk.waves.hywaves.plots import plot_dynamic_forcing

        return plot_dynamic_forcing(
            self.aoi_gdf,
            self.goals_config,
            offshore,
            wind=wind,
            water_level=water_level,
            wind_name=_forcing_name("wind"),
            water_level_name=_forcing_name("water_level"),
            title=display_title(f"Dynamic met-ocean forcing ({self.model})"),
        )


__all__ = [
    "CASES_RECORD",
    "CASES_TABLE",
    "CASE_KINDS",
    "FORCING_VARS",
    "HyWavesWrapperSetup",
    "SITES_FILENAME",
    "WRAPPERS",
    "cases_dir",
    "dynamic_parameters",
    "dynamic_run",
    "generate_cases",
    "grid_file",
    "save_cases",
    "saved_cases",
    "slurm_kwargs",
    "templates_dir",
]
