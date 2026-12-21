# CLAUDE.md — HyGloW

Guide for maintainers and coding agents: the rules, how a case works, and the decisions
that are settled. History and numbers live in the docs below, not here.

## What it is

**HyGloW** (project) / **HyWaves** (method): offshore hindcast -> nearshore waves without
running a spectral model every hour. Per offshore *goal*, a few hundred stationary SnapWave
or SWAN runs train an **MDA -> PCA -> GP** metamodel; the nearshore series (bulk or spectra)
is the **linear sum of the goal spectra**. Dynamic runs (every hour, all goals, optional wind
and water level) validate the sum. No wind in the reconstruction.

| Repo / path | Role |
| --- | --- |
| `hywaves/` | One module per command (`start`, `validate` = the case rules, `publish`, `snapshot`, `update`), `common.py`, `cli.py`, the case `template/` (canonical) |
| `Netherlands/`, `Samoa/`, `NewSouthWales/` | The paper cases (Netherlands = reference, latest code). `NorthCarolina/`: not a paper case. `Tyndall/`: planned (README + `sketch/`; with HyTC, README). `Balearic/`: published 2026-12-15, sector margin open. `DeltaEbro/`: published (11 not run, no spectra). `Okinawa/`: in progress (2026-12-18, branch `feature/okinawa`; built with scripts in `tmp/`, not the notebooks) |
| `ExploreJapan/` | Not a case: first look at Japan (candidate AoIs, bathymetry sources, NOWPHAS buoys in GLOBES; `explore_japan.py` rebuilds the table and map; Ryukyu checks: gauge exposure, raw WHACS vs gauges 1979-2024) |
| `GUI/` | Dash results explorer, reads only `{Case}/portal/` |
| `deck/` | Slide deck (GitHub Pages) built from the `portal/` bundles |
| `~/BlueMath_tk` | **bluemath_tk**: all generic code (`waves/hywaves/`, `waves/{altimetry,calibration}`, wrappers `wrappers/{snapwave,swan}/` = `_wrapper/_utils/_plots.py`) |
| `~/BlueMath` | Examples, branch `hywaves/netherlands`: `climate_services/hindcast/HyWaves_Netherlands`, `toolkit/data/` (IMOS, SWOT, WHACS notebooks on the public Zarr stores) |

## Docs (read the one you need)

| File | Holds |
| --- | --- |
| `README.md` | Users: install, start a case, offshore data (WHACS archive) |
| `hywaves/README.md` | The method (physics in one page), resources and timings table, commands |
| `hywaves/RECONSTRUCTION.md` | How the reconstruction uses the machine, the store, buoy timings, open points |
| `hywaves/WIND.md` | Wind: what was tried, the numbers, the options (the one doc with numbers) |
| `<Case>/README.md` | One line per notebook, the JSON keys, case-only notes and how to resume runs |
| `*/numerical_tests/README.md` | Model-setup tests (Netherlands: templates, SnapWave vs SWAN; Samoa: linear sum vs dynamic) |
| `Netherlands/dashboard/README.md` | The 2013 dashboard and the first-iteration conclusions |

## Environment and commands

- Python: `~/miniforge3/envs/bluemath-312/bin/python` (bluemath_tk editable from
  `~/BlueMath_tk`). No GPU on the login node. After importing bluemath_tk, `gpd.read_file`
  needs `GDAL_DATA=$HOME/miniforge3/envs/bluemath-312/share/gdal`.
- Models run as SLURM arrays (`wrapper.run_cases_slurm(**sim.slurm_kwargs())`); arrays <= 9999
  tasks and 20000 job records (bigger runs in `OFFSET` blocks). SWAN: one serial `swan.exe` per
  task (module `swan/4151`; MPI misplaces `BOUNDSPEC ... VARIABLE PAR` on unstructured grids),
  partition `geocean` only: that build dies with "Illegal instruction" on the `sci` nodes. The
  `PROJECT` number takes 4 characters (templates write `case_num % 10000`): longer, SWAN stops at
  once with no output while SLURM reports COMPLETED; check `output_sites.tab` before postprocessing.
  SnapWave: module `snapwave/b663c81-wind2` (boundary spectra centred on each point's
  direction; the default since 2026-11-16), loaded by name in the case JSON. Upstream
  (danoroelvink/SnapWave), in `/lustre/geocean/WORK/users/javiert/software/snapwave/`: the
  PR `upstream/` branch `perpoint-boundary-direction` (text `pr_perpoint_direction.md`, tests
  `pr_tests/`) and the follow-up issue `upstream_issue.md`.
- `/lustre/geocean/WORK` has two pools; if writes fail with a full disk, check `lfs df` and
  `lfs getstripe -d` (NorthCarolina README).
- **bluemath-312 library versions** (bit of a mishmash — check before assuming the API):
  rioxarray is old (`rio.transformer()` does not exist; `rio.transform()` is wrong after
  `sel` — build the affine from the coordinate arrays; `clip_box` has no `crop=` kwarg),
  rasterio 1.5 (`features.shapes()` yields `(GeoJSON dict, value)` tuples; wrap with
  `shapely.geometry.shape`), shapely 2.1 (plain geometries have no `.crs`/`.to_crs` —
  `shapely.ops.transform` with a pyproj `Transformer`). `open_rasterio` gives descending
  `y`: a label `sel(y=slice(lo, hi))` on it is **empty** — slice `hi..lo`. Xarray scalars
  (`ds.x.min()`) are 0-d DataArrays: wrap in `float()` before `np.clip`. matplotlib
  `tripcolor` takes no `add_colorbar=` (xarray `.plot.imshow` does).
- **The shared terminal**: the user's VS Code terminal (also the agent's) freezes mid-session;
  foreground commands then queue invisibly. Long jobs: `nohup <cmd> > /tmp/<name>.log 2>&1 &`
  (prints are block-buffered to the file — poll the log and `pgrep -af <script>`, don't wait
  for intermediate output); `read_files` on the log works even when the terminal is stuck.
- **DestinE EDH** (ERA5): `data.earthdatahub.destine.eu` hung *every* authenticated request
  (server-side, even a bogus key) on 2026-12-18; the EDH key lives in `~/.netrc`
  (`machine api.earthdatahub.destine.eu`) — extract with awk, never echo it. The JODC
  J-EGG500 file page (`/jodcweb/vpage/…`) 404s (site reorganization) — J-EGG500 is a 500 m
  grid anyway.
- Heavy data (`*.nc`, `*.zarr`, `*.tiff`, `*_CASES_*`, `outputs/`, `logs/`, `tmp/`) is
  git-ignored and huge: don't scan it recklessly.

```bash
python -m hywaves validate <Case>/ [--publish]
python -m hywaves publish  <Case>/                   # -> portal/, commit it (book/ is git-ignored)
python -m hywaves snapshot <Case>/ <tag> --note "…"  # portal/ -> portal_<tag>/ before a re-publish
python -m hywaves update   <Case>/ [--dry-run]       # case utils/ <- template
python -m unittest discover -s hywaves/tests -t .    # hywaves tests
cd Netherlands && PYTHONPATH=. python -m unittest discover -s ../hywaves/tests/case_utils -t ../hywaves/tests/case_utils
cd ~/BlueMath_tk && python -m unittest tests.waves.test_hywaves tests.waves.test_hywaves_plots tests.waves.test_hywaves_store tests.waves.test_hywaves_depth_cap tests.waves.test_hywaves_resources tests.waves.test_fetch tests.waves.test_altimetry tests.waves.test_calibration tests.waves.test_globes tests.topo_bathy.test_mesh_domain tests.core.test_resources tests.core.test_core_metrics
cd GUI && python app.py                              # http://localhost:8050
```

## Rules

1. **Latest working code only, zero legacy.** No backward compatibility, old keys, fallbacks or
   dead code in hywaves or `template/utils/`; migrate the template and the case being worked
   on. Old cases stay reproducible through their vendored `utils/` and the bluemath_tk commit
   in `.hywaves/manifest.json`. Small, simple functions; generic code goes to bluemath_tk,
   HyGloW keeps the JSON/case layer.
2. **`hywaves/template/` is canonical.** General fixes go there (tests in
   `hywaves/tests/case_utils/`), then `python -m hywaves update <Case>/`. Case-only code stays
   in the case (e.g. `Netherlands/utils/buoy_archive.py`). Say which copy you edit. Machine
   settings are passed as resources, never hard-coded.
3. **Case rules live in `hywaves/validate.py`.** Changing what a case provides: `validate.py`,
   `publish.py`, `hywaves/tests/` and the Reference below together.
4. **The GUI reads only `portal/`**: extend `publish.py`, never make the GUI read `outputs/`.
5. **Notebooks are thin** (logic in `utils/` or bluemath_tk). Edit sources only (a JSON
   round-trip that keeps outputs byte-for-byte); don't strip outputs unless asked. The user
   launches long runs (models, fits, reconstructions); prepare them.
6. **Refactors are checked numerically**: snapshot outputs on Netherlands data before, compare
   after (script in the scratchpad).
7. **Docs stay minimal**: only the files in the Docs table, notebook markdown and short
   GUI/deck READMEs. Method details go in bluemath_tk docstrings, maintainer facts here.
   **No metrics in docs** (they go stale): the conclusion in words and where to see it;
   timings and settings are fine. Exceptions: `WIND.md`, and a plan while it is a plan.
8. **Style**: Python 3.12, type hints, `from __future__ import annotations`, NumPy
   docstrings, `pathlib`, loggers `hywaves.*`; sparse comments.
9. **Honest numbers**: in answers, quote what was computed, with period, MDA size and set;
   flag doubts about physics or data.
10. **Data access stays general**: satellite stores are read from the public
    `https://geoocean.unican.es/zarr/...` URLs (the cluster address only as a local option).
    WHACS is read from a local copy of CSIRO's archive (users download it or ask GeoOcean).

**Git**: PRs to `main` of `GeoOcean/HyGloW` from branches; messages
`[JTH] short lowercase description`; commit only when asked; after publishing, commit `portal/`.

## How a case works

- Notebooks run from the case folder; `utils.config` loads `<Case>/<Case>.json` on import
  (`PATHS`, `SIMULATIONS`, `METAMODEL`, `FORCING`, `SATELLITE`, `SWOT`, `resolve()`, `load_goals()`,
  `open_offshore_waves()`); restart the kernel after editing the JSON. No hard-coded paths.
- Pipeline: 01 topobathy (GEBCO, optionally merged with local sources) -> 02 mesh -> 03
  observations + output sites -> 04 goals -> 05 training cases -> 06 fit + holdout -> 07a
  offshore (`07a_Offshore_WHACS`: `utils/whacs.py` reads the goal nodes from the archive
  `/lustre/geocean/DATA/CSIRO/WHACS/global-smc`, 1979 to 2026-01, ~1 min/year with 16 workers;
  or ERA5) -> 07b satellite calibration -> 07c CODEC water level (ends 2018) + ERA5 wind ->
  08 dynamic runs (08b storms and maps) -> 09a breaking ceiling check (section 0, the Tp-band ceilings of the portal, any model; the rest SnapWave) -> 09b linear sum vs
  dynamic -> 10a buoys -> 10b SWOT -> 11 spectra -> 12 GUI figures. Save cells of 06/09a/09b/10a/10b/12 write the `outputs/` that `publish` bundles.
  Long chains are case scripts in `<Case>/tmp/run_*.sh` (the case README says which), launched
  detached (`setsid nohup <script> > logs/<x>.log 2>&1 < /dev/null &`) so they outlive the agent
  session. A chain that waits with `pgrep -f "<text>"` must not be launched by a command whose own
  line contains that text (the launcher stays alive as its parent and the wait never ends): launch
  with a one-line command, or wait on a PID.
- Conventions: directions nautical, coming-from, clockwise; goal `angles` = `[left, right]`
  (left may be negative across North); goal ids are string ints. **Metrics reference first**
  (`bluemath_tk.core.metrics`): bias = estimate − reference, R² normalised by the reference,
  reference on the x-axis.
- Model: `simulations.model` (`snapwave`|`swan`) + `simulations.<model>` (`grid_file`,
  template and cases folders, `slurm`). Each model has its own cases folders; `split.json`
  records the model and artefacts refuse to mix. SWAN: predict `tp` (PCA target), not `"raw"`.
- **Buoys** (03): look in **GLOBES** first (`/lustre/geocean/DATA/GLOBES/GLOBES1/GLOBES1_ALL`, ~1,700
  stations of many providers, one text file each: header with position and buoy depth, hourly Hs, Tp,
  Tm, Dir, Sp, keep flag `FL2`; bulk only; usage terms per header). Station list and reader:
  `bluemath_tk.waves.globes` (`globes_stations(dir, bbox)`, `read_globes(path)`). Spectra: CDIP (`bluemath_tk.waves.cdip`) or the provider. Check which spreading
  a buoy gives (peak or whole-band) before comparing it with `spr`.
- **Output sites** (03, `geometry.output_sites`): isobaths traced on the topobathy blanked
  outside the mesh, mesh nodes in polygons, buoys; each gets `mesh_depth` and `status` (`ok`
  only if inside the mesh and `mesh_depth + bounds.wl[0] >= min_depth`). Saved once in
  `outputs/output_sites_{model}.csv` (`# grid:` header); everything reads its `ok` sites.
  `hs = 0` is a valid zero contribution. `site_filter` removes failing sites per goal
  (`split.json` `removed_sites`).
- **Training cases** (05): `generate_cases` keeps the cases already built (`cases.csv` +
  `cases.json` in the metamodel cases folder, `save_cases`): raising `num_samples_per_goal` draws
  only the samples each goal lacks (appended, folders keep their row numbers), built and run alone
  (`cases_to_build` / `cases_to_run`); other bounds, steepness or sectors refuse (new folder). Then
  postprocess every case and refit 06 (`force_retrain=True`).
- **Metamodel** (`utils/metamodel.py`): inputs `hs, tp, dir, spr, wl` (LHS, steep seas dropped
  by `max_steepness`); predicts absolute nearshore fields. **Sets** (`metamodel.sets`:
  `buoys`, `isobaths`, ...) = PCA + GP per site group on the same cases; every call names its
  set. **Resources: the user decides**: `fit_resources()` / `reconstruction_resources(...)`
  print the machine and a proposal (<= 75 %, never SLURM) and return an editable object passed
  as `resources=` (required) to `fit_all` / `reconstruct` / `goal_contributions` /
  `sum_contributions`; notebooks have one resources cell before the first heavy call.
- **Reconstruction**: `reconstruct(time, n, metamodel=, spectral=, wl=0|"forcing",
  depth_cap=, ...)` reads a store per setup (`tmp/reconstruct/{offshore}/{set}_mda{n}_{model}_
  {bulk|spectral}_wl-{wl}[_spectra].zarr`, chunk 1 site x 1 month, rebuilt when the setup or
  an input changes), computes only missing site-months and returns the requested times.
  `reconstruction.variables` are wavespectra stats of the summed spectrum (bulk = one
  partition per goal), so `tm01` is a stat, never predicted; comparisons keep what both sides
  have. Internals: `hywaves/RECONSTRUCTION.md`.
- **Validation** (`utils/validation.py`): holdout `validate` / `sweep_all`; `compare(reference,
  estimate)` -> `Comparison`; Hs pairs outside 0-15 m are dropped. Site metadata:
  `geometry.site_meta`; ok buoys: `onshore_sites.list_snapwave_buoy_sites()`.
- **SWOT validation** (`utils/swot.py`, `swot` block; generic parts in
  `bluemath_tk.waves.altimetry`: `altimeter_in_box`, `swot_nadir`, `screen_with_nadir`,
  `SquareGrid`, `grid_passes`). 07b section 6: KaRIn within `goal_radius_km` of each goal
  node vs raw and calibrated hindcast. 10b: fixed `cell_km` (2 km = the pixel) UTM grid;
  only cells with ok nodes of `swot.sets` are kept; per cell and pass the KaRIn pixels whose
  centre falls in it (median), cached in `tmp/swot/` (independent of model, MDA, set); per
  set the `node_statistic` of the reconstruction (bulk, `wl=0`, cap as configured) at the
  cell's nodes at the pass time; baseline = offshore at the nearest goal. Per-cell bias,
  pooled RMSE (one pixel is noisy); buoy cells give SWOT vs buoy too; `set_ranking` on shared
  cells. `outputs/swot_validation/` (pairs stay out of the portal).

## Settled decisions (why: `numerical_tests/`, notebooks, the dashboard)

- *Boundary forcing*: the sum equals an all-goals run only if each goal case puts a fraction
  w of its energy along the boundary and the fractions add to 1. SnapWave: two nearest goals,
  inverse distance in energy; wind2 centres each boundary spectrum on its own direction (the
  old build used one direction for the whole boundary: wrong for dynamic runs on a closed
  ring, `Samoa/numerical_tests/`). SWAN: spectra interpolated linearly along the boundary,
  ends take the nearest goal (`boundary_par_table`).
- *SnapWave setup*: the enclosure holds only the open boundary (`open_boundary_nodes`;
  `simulations.snapwave.coast_depth` follows the outline to the coast for meshes built
  elsewhere); `upwindref = 1`, `niter = 200`; `sector = 360`; boundary `spr` <= `MAX_SPREAD`
  55° (SnapWave's `cos^ms` spreading inverts above 57.3°; only the boundary is clipped, so
  where the hindcast spread is broad the buoys are the referee, not the dynamic run).
  Non-converged runs (last error > 0.01) are dropped (cases) or NaN (dynamic hours).
- *SWAN*: ADCIRC `.grd` with counter-clockwise triangles; ~32 min/case serial (SnapWave
  ~2 s). Physics: dynamic `GEN3 KOMEN`; no-wind cases `OFF QUAD` + `OFF WCAP`; friction
  `JONSWAP CONSTANT 0.019`. Not for the paper (SnapWave is).
- *Partitions*: 07a writes them as the hindcast gives them; 07b closes them on the bulk
  (`satellite.close_partitions`, default true; `calibration.closed_hindcast`), so only `*_cal`
  is closed. WHACS writes the wind sea + 3 swells (WW3 `NOSWLL` = 3): the energy of further
  swells is in `hs` only (07b section 0: large in Samoa, negligible in the Netherlands).
- *Satellite calibration* (07b, IMOS passes, one median per pass): per goal, step 1 the
  Mínguez 2011 directional energy fit (sea/swell x 16 sectors), step 2 a `QuantileMapping`
  with a constant offset beyond the goal's tail quantile (`tail_quantile_for`, 5 passes above
  it). Judge it on the deep buoys (07b section 5) and per goal on SWOT KaRIn (07b section 6),
  never on the IMOS passes. Use quantiles, not bins of observed Hs. Altimeter circle `radius_km`
  (50 km); `radius_km_by_goal` narrows it for a goal sheltered by an island, where the wide
  circle takes in a rougher open sea and the fit overshoots (Balearic goal 11, 15 km: SWOT
  decided); `pairs.json` records the pair settings and `pairs.csv` is rebuilt when they change.
- *ERA5 partition periods*: Tp / Tm-1,0 per case from hours with one dominant partition.
- *Depth cap*: Hs <= ceiling(Tp) x depth (ceiling = highest Hs/h of the training cases whose
  boundary Tp is in the band of the summed sea's Tp, `depth_cap.TP_BANDS`; depth = mesh depth
  + mean goal level); the store keeps the plain sum, `reconstruct` returns the capped one. Not from the dynamic runs: one year does
  not reach every site's ceiling (leave-one-storm-out cut Xaver at 20 m). Not the mean of the
  breaking cases: circular, and few training cases break at 10-20 m. Not a per-site formula of the
  local steepness (Netherlands `09a_Breaking`, 2026-12-03): it falls with s almost everywhere and
  matches the bands (at a site, s and Hs/h move together for a Tp: same information), but the
  per-site fits are noisy and need Hs to compute s. Samoa (`max_steepness` 0.06, 2026-12-04): it
  falls with s only where breaking is common (5 m, Apia); deeper, and at short Tp everywhere, both
  ceilings are the edge of the training range, not breaking, but the cap only acts at 5 m and Apia
  and brings the sum closer to the dynamic run there (09b). The ceiling is SnapWave's (Hmax = `gamma` x h
  on Hrms, `gammax` hard limit, Baldock dissipation ∝ 1/T, γ inside it at every Hs): swell vs
  wind sea only through T. `tanh` borrows Battjes and Stive's shape, not their quantity (their γ
  is a model parameter against offshore s0).
- *Wind*: not in the reconstruction; dynamic-run forcing only (`_wind-on`/`_wind-off`/
  `_wind-only`). If added: a wind-only term damped by the sea already there (`hywaves/WIND.md`).
- *SWOT KaRIn*: some quality-0 passes read 4-8 m in 2 m seas (flag and pixel spread do not
  show it). Every KaRIn value is screened against the SWOT nadir of the same pass (IMOS
  satellite `SWOT`, 1 Hz within 100 km and 15 min, median): dropped if higher than it by more
  than max(0.75 m, 25 %); one-sided (near the coast KaRIn is rightly lower than the nadir
  offshore); real storms pass. Reproduces the BlueMath notebooks at the Cantabrian node. A
  grid cell where more than `max_screened` (25 %) of its passes fail is not scored at all:
  KaRIn reads persistently high there (reef and surf cells in Samoa). KaRIn reads +0.2-0.3 m
  high below 1 m Hs; the first ~2 km from the coast are masked (5 m isobath mostly empty).
  Grid cells, not circles around sites: no thinning, no shared pixels, one method for
  isobaths, polygons and buoys.

## Reference

**`validate.py` checks**: `{Case}/{Case}.json` (`name`; `description` at publish; `paths`
strings; `TODO`s are gaps); goals JSON `{"goals": {"1": {"target": {"longitude",
"latitude"}, "angles"}}}`; observations GeoJSON (Points, unique `instrument_id`,
`measured_depth`); `offshore_waves` list (`name`, `data_path`, optional `hindcast` = goals-JSON
hindcast key, optional `archive` = local archive 07a reads); `outputs/goal_*/<set>/
validation_metrics.csv` (`goal, metamodel, mda_candidate, group, variable, n, bias, rmse,
r2`); the `metamodel`, `simulations` (bounds, `max_steepness`, model block,
`output_sites_config`, `min_depth`), `forcing`, `satellite` blocks; the sites CSV (present,
grid matches, every set selector names ok sites); the `swot` block (keys, `sets` are
metamodel sets, `offshore` entries exist: a gap until 07b) and `outputs/swot_validation/`
(`cells.csv`, `*/metrics_groups.csv` columns); `outputs/breaking/band_ceiling_summary.csv` columns
(optional: a warning when absent); `portal/` staleness.

**`portal/`** (`publish`): `case.json`, `goals.json`, `observations.json`, `aoi.geojson`,
`isobaths.json`, `output_sites.json` (ok non-buoy sites), `validation_metrics.csv`,
`metamodel_validation/`, `buoy_validation/` (`*_summary_*.csv`, prefix `onshore`/`offshore` =
the GUI's buoy type; `figures/<site>.png`), `swot_validation/` (`cells.geojson`, `cells.csv`,
`settings.json`, `set_ranking.csv`, `<set>/metrics_cells.csv`, `metrics_groups.csv`,
`buoy_metrics.csv`; the GUI case map draws the cells), `depth_cap/band_ceiling_summary.csv`
(09a: per site group and Tp band, `n_sites`, mean, p10, median, p90 of the Hs/h ceilings; GUI
tab Depth Cap), `gui_figures/` (fig01-fig04), `book/` (Jupyter
Book, git-ignored, copied to the server by hand), `manifest.json` (`hywaves_version`,
`bluemath_tk`, `case`, `model`, `published_at`, `skipped`, `files`, `sources`). Missing
sources skip a layer. Snapshots `portal_<tag>/` are never re-published. Case manifest
`.hywaves/manifest.json`: `hywaves_version`, `source`, `created`/`updated`, `bluemath_tk
{version, commit, branch, dirty}`, `notebooks`, `engine_files` (hashes of `utils/`). Cases
carry no `tests/`.

## Where we are (2026-12-18)

hywaves **0.19.0** merged into `main` (PR #15); bluemath_tk `feature/hywaves-swot` merged into
`develop` (PR #173), including the GP prediction with the fit's Cholesky jitter
(`CHOLESKY_JITTER`: fixed NorthCarolina's holdout at MDA 800; bit-identical where the plain
Cholesky works) and `read_his_file` relabelling SnapWave's `tp`/`dir` (its his file calls the
mean direction and the boundary-mean Tp "peak"; the existing case files were relabelled in place
2026-12-12, data and mtimes unchanged).

- **Netherlands and Samoa**: re-runs done and published (wind2, sector 360, spreading clip, per-goal
  `WHACS_cal`, new training bounds, `dw`); notebooks 09a/09b/10a/10b; snapshots `portal_sector180/`,
  `portal_2026-09/`. Samoa: the four USGS 2015 ADCPs are buoys (Hs only); 10a also over 2019-2026
  with `wl=0` (`tmp/run_10a_period.py`, notebook in `logs/`); 11 compares every buoy with spectra.
  Old runs deleted 2026-12-08 (Samoa and NewSouthWales; portal snapshots kept); evidence runs
  kept: Samoa `*_wind1-gita2018`, `tmp/linearity_test`, NorthCarolina `tmp/dano_check`.
- **Breaking settled (2026-12-03)**: the Tp-band cap stays (Settled decisions); `09a_Breaking`
  is the check (`utils/breaking.py`; `dw` in the joined case files, `POINT_VARS`). On Samoa's reef
  flats the training cases reach Hs/h far above SnapWave's own limit: without wind SnapWave limits
  only the energy used for dissipation, not the stored node energy (point 5 of `upstream_issue.md`).
  Kept as is: the cap already corrects the sum where it matters.
- **SnapWave upstream PR pushed (2026-12-02)** (per-point boundary direction + strict sector
  check, commit 5afb281; text and tests above). Same results as the `b663c81-wind2` module at
  `sector = 360` (that module = upstream without #14 + the two lines). Next: open the issue
  (`upstream_issue.md`, six points); after the merge, a module from the merged commit (keep wind2),
  then the `setup` line in the template and case JSONs. With `upwindref = 1` the directional grid
  is not periodic at `sector = 360` (seam at the mean direction + 180°): it pulls down the
  all-goals (dynamic) run, not the sum (`software/snapwave/pr_tests/seam_sweep.py`); in Samoa the
  buoys are the referee. The Netherlands boundary comes from one side (seam behind the waves).
- **NewSouthWales and NorthCarolina done and published (2026-12-05/08)**, chains in each case's
  `tmp/` (README): NewSouthWales re-trained (Tp 2.5-25 s, `max_steepness` 0.07: 19,890 cases),
  08 in 2016, 10a also 2019-2026 (`wl=0`), 0.9.0 portal kept as `portal_v0-9-0/`, no ERA5 wind
  (`EDH_API_KEY`). NorthCarolina (not a paper case) migrated to 0.19 on the 14,770 cases of
  2026-11-16, 08 in 2018; compared with the delivered `snapwave_NC_his.nc` (13a-13d, 2026-12-11:
  its boundary is daily means and its Tp a mean period; case README); 11 waits for the CDIP spectra. 10b skips the buoy comparison when no buoy has Hs in the SWOT period
  (`validation.buoys_with_hs`; NewSouthWales has only Collaroy5 there).
- Chains wait on the whole SLURM queue of the user: one case's SLURM work at a time.
- **Balearic started (2026-12-13)**, branch `feature/balearic`: one closed ring around the archipelago,
  sandbar-scale mesh at Cala Millor (20 m, `utils/balearic_mesh.py`), 08 in 2020 (Gloria, `wl=0`).
  01 merged GEBCO 2025 + GSHHS coastline, EMODnet 2024 (LAT, -0.157 m) and the SOCIB Cala Millor
  survey of 2023-06-15 (later surveys read 12-17 % shallow below 4 m; case README). bluemesh2d 0.2.1
  installed `--no-deps` (a plain install upgrades numpy). 02: 170,625 nodes (20 m bay, 50 m band). 03:
  4 buoys (hs, tp, dir; no spectra; the Puertos del Estado ones from GLOBES 1, `/lustre/geocean/DATA/GLOBES`:
  PORTUS data plus depths and 2023-2026), Cala Millor polygon `fraction` 0.25, isobaths `smooth_m` 100.
  04: 20 goals at 30 km (bluemath_tk branch `fix/hywaves-land-crop`: `prepare_case_hindcasts` clips
  the world land to the box; with `waves.globes` and `topo_bathy.mesh_domain`, committed 2026-12-15, PR to `develop` pending). 2026-12-14 night: `tmp/run_night.sh` (07a, 07b, 07c
  water level) then `tmp/run_night2.sh` (`set_bounds.py`, 05, 08 in 2020); 06 waits for the user.
  2026-12-14: 07b failed overnight (no `WHACS_cal` entry yet); re-run with goal 11 at 15 km; 05 submitted
  (17,580 cases), 06 (`tmp/run_06.sh`, 75 % of the machine) and 08 follow automatically.
  06 done, MDA 800 for every set; `tmp/run_after06.sh` (reconstruction 2020, 08b-10b, 12; 11 not run).
  The AWAC's excess under SW/W offshore seas is SnapWave's (SWAN on the same mesh and boundary
  keeps the bay in the lee, `tmp/swan_test.py`; README Known limit): 10a scores the AWAC per sector.
  2026-12-15: chain done and published (portal, GUI catalog, deck). The sum sits below the dynamic run and
  SWOT because `valid_timesteps` drops goal-hours outside the goal's `angles`, which on a closed ring still
  put energy in (`tmp/linearity_test.py`: exact sum of all goals = dynamic; `tmp/linearity_swan.py`: real
  within ~30° past the edge, SnapWave artefact beyond).
  **2026-12-18/21: SWAN version** (user: same cases, sectors, calibration and MDA 800 as SnapWave; only `tp`
  predicted): `tmp/run_swan.sh` / `run_swan_resume.sh`, published (`portal/` = SWAN, `portal_snapwave/` = the
  SnapWave version; both in the GUI dropdown); SnapWave outputs and notebooks in `tmp/outputs_snapwave/`,
  `tmp/notebooks_snapwave/`; tables `logs/swan_vs_snapwave.txt`. SWAN fixes the lee excess and its sum matches
  its dynamic run; every third hour of 2020 scores the buoys like the full year. Open (user, not now): a sector
  margin (with SWAN the energy past the edge is real: Mahón, `tmp/mahon_check.py`); SWAN reads lower than SWOT
  (no wind sea; `tmp/run_swan_wind.py`: ERA5 wind closes the AWAC deficit under N-W seas, not at the deep buoys).
  Depth cap with SWAN: boundary-Tp bands kept (`tmp/cap_consistency.py`).
- **DeltaEbro started (2026-12-14)**, same working tree: coast-normal box Altafulla-Alcossebre (laterals
  are open boundary, NewSouthWales-style), 50 m mesh along the delta front, 08 in 2017 (January storm,
  CODEC `wl`). 01 done: GEBCO 2025 + GSHHS under EMODnet 2024 (LAT, -0.166 m) under the ICGC
  topobathymetric model v2r1 (1 m, 2022-2024, delta and both bays). 02 done: land = ICGC (> 0 m)
  in its footprint, GSHHS south of the Sènia, sea split along the ICGC coastline (closes the Ebro mouth
  and the La Banya salt pans); 50 m to 10 m depth and 100 m to 15 m around the delta (bays in): 126,908
  nodes. 03: 4 buoys (GLOBES Tarragona and Costera de Tarragona; ICATMAR ERDDAP Cap de Tortosa and Tarragona, recent
  only, Tp = `VGTPK_WAVE`), DeltaFront sites `fraction` 0.06. 04: 5 goals >= 40 km off the mainland (user: coastal goals had WHACS
  at half the altimeter Hs and 07b doubled them, steepness up to 0.24). Mesh helpers for both:
  `bluemath_tk.topo_bathy.mesh_domain` (`sea_domain`, `cap_size_function`). 2026-12-14: `tmp/run_chain.sh`
  (07a, 07b, 07c wl, `set_bounds.py`, 05, 08 in 2017; stops before 06; `tmp/guard_bounds.sh`
  stops it if WHACS_cal storm steepness > 0.1). `calibration.buoy_check` drops buoys without shared hours.
  2026-12-14 evening: 07a-07c, bounds, 05 (3,155 cases) done; 08 2017 on SLURM; 06 (`tmp/run_06.sh`, 75 %)
  stopped by the user until Balearic's after-06 chain ends. 06 (631 cases/goal) still improving at MDA 450:
  2026-12-15 `tmp/run_extend.sh`: 1,600 samples/goal on top of the built cases (+1,955), MDA up to 800,
  first fit kept in `tmp/06_631cases/`. 06 done, MDA 800 for every set; `tmp/run_after06.sh` (reconstruction 2017,
  08b-10b, 12, publish; 10a 1992-2018 CODEC and 2019-2026 `wl=0`; 12 on Costera de Tarragona). Open: at the deep
  Tarragona buoy small seas come out too high (absolute-Hs metamodel, few small training seas; hywaves README plan), and the
  NW offshore-wind sea is missing (no wind in the reconstruction).
- **Okinawa started (2026-12-18)**, branch `feature/okinawa`, built with scripts in `tmp/`
  (`make_domain`, `make_goals`, `make_whacs`, `make_codec`, `make_mesh`, `plot_mesh`; the case
  README documents the resume order): closed ring (592 km, deep water on the boundary) around
  Okinawa Island + Keramas + Ie/Izena + Kume Islands; Yoron (Kagoshima) out. Topobathy = GEBCO
  2026 + GSHHS L1 (J-EGG500 dropped: 500 m grid, JODC page 404). 14 goals on the 5 km inner
  ring. WHACS 1979-2026 and CODEC 1979-2018 at the goals done. Mesh 205,578 nodes / 405,879
  triangles (user budget <= 300 k nodes: 40 m over the reef flat/bay — zones clipped to depth
  > -25 m, `shallow_zone` in `tmp/make_mesh.py` — 120 m strait bands, depth rule 250-2500 m; a 30 m cap
  on the whole zone box gave 579 k nodes: cap by depth, not by box). **No ERA5** (DestinE hub
  refusing authenticated requests; `tmp/make_era5.py` + `run_era5.sh` ready) and **no wind**
  (user decision) — JSON has neither. No buoys in the area: the two NOWPHAS fixed directional
  gauges (Naha Port, Nakagusuku Bay Port, DWDM 1973-2024; `ExploreJapan/stations.csv` rows
  63-64) are the observations. Dynamic runs limited to 1979-2018 (CODEC). Open (Monday): 03
  observations + output sites -> 05 metamodel cases -> 06 -> 08 -> 08b-12.
