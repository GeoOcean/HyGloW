# SWOT validation plan

Plan (2026-11-23, Step B revised 2026-12-02; not started) to validate the reconstruction
at the output sites against SWOT KaRIn on a 2 km grid, automatically, for every case. Like
`WIND.md`, it keeps the numbers that motivated it; when it is built, the method moves to
docstrings, the notebook and `CLAUDE.md`, and this file goes.

## Data

- SWOT KaRIn wind-wave store: `https://geoocean.unican.es/zarr/SWOT/swot_karin_windwave.zarr`
  (2 km pixels, 2023-03 to now, per-pixel `swh_karin_qual`, `dist2coast`, `depth`, `cycle`,
  `pass`). Read with `bluemath_tk.waves.altimetry.altimeter_near_points` (one read for many
  sites). Public URLs in the case JSONs (users off the cluster).
- SWOT nadir altimeter: in the IMOS store `https://geoocean.unican.es/zarr/IMOS/imos_altimeter_dm00.zarr`,
  `satellite` 17 (same pass as KaRIn, at the same time, ~60 km away).
- Period: 2023-07 (science orbit) to 2026-01 (end of WHACS).
- KaRIn reads 0.2-0.3 m high below 1 m Hs and is unbiased above 2 m (against buoys).

## KaRIn artefacts: a quality check is required first

Found at the Cantabrian node (-3.8, 43.7), 2023-07 to 2026-01, WHACS against KaRIn
(5 km median, qual 0, dist2coast >= 2 km): RMSE 1.06 m, r 0.79 on 155 passes, against
0.36 m, r 0.975 for WHACS vs the IMOS altimeters (50 km). About 6 passes read 4.5-8 m
where the SWOT nadir on the same pass read 1.5-2.9 m (2024-02-09, 2024-04-30, 2024-09-05,
2024-09-23, 2024-10-17, 2025-03-22); real storms (2024-03-01, Darragh 2024-12-08, Herminia
2025-01-27) agree with the nadir. `swh_karin_qual` and the pixel spread do not flag them,
and an artefact can cover the whole 30 km around the site.

Screen used in the BlueMath notebooks (`toolkit/data/WHACS_Validation_Zarr.ipynb`,
`WHACS_Node_Selection_Zarr.ipynb`, function `screen_with_nadir`, 2026-11-23): drop a KaRIn pass
(5 km median) that is **higher** than the SWOT nadir of the same pass (IMOS passes within 100 km,
satellite `SWOT`, +-15 min) by more than max(0.75 m, 25 %); one-sided, because near the coast
KaRIn is rightly lower than the nadir offshore. At that node it drops 11 of 155 passes and WHACS
vs KaRIn goes to RMSE 0.41 m, r 0.971 (altimeters: 0.36 m, 0.975). A two-sided variant on the
30 km KaRIn median plus a 5 km / 30 km spike ratio <= 1.5 gave a similar result.

To do: move `screen_with_nadir` to `bluemath_tk.waves.altimetry` with tests, plus a helper for
the SWOT nadir passes near a point (the IMOS read + `satellite == SWOT` lines the notebooks
repeat); the notebooks then import both. Check the tolerance on nodes of Samoa, NSW and the
Netherlands.

## Step A: SWOT at the goal nodes (07b section 6)

Independent check of the satellite calibration (fitted on IMOS): KaRIn (with the check)
against `WHACS` and `WHACS_cal` at each goal node, the same metrics and tail quantiles as
section 5. Cheap (minutes). Questions it answers: the per-goal tail (Samoa goal 8 overshoots
at p99.9 on the Aunu'u buoys) and NSW, where calibration makes the Eden buoy worse.

## Step B: validation on a 2 km grid over the output sites

Changed 2026-12-02: instead of a footprint around each site (thinned isobaths, 5 km radius,
depth-ratio filter), the domain is cut into fixed 2 x 2 km cells, the size of a KaRIn pixel.
Each cell is compared with all the ok nodes inside it, per set. Simpler, no thinning, no
pixels shared between sites, one method for isobaths, polygons and buoys, and at 2 km the
depth inside a cell varies little.

### Configuration (`validation.swot` in the case JSON, checked in `validate.py`)

```json
"swot": {"data_path": "https://geoocean.unican.es/zarr/SWOT/swot_karin_windwave.zarr",
         "nadir_path": "https://geoocean.unican.es/zarr/IMOS/imos_altimeter_dm00.zarr",
         "period": ["2023-07-01", "2026-01-31"], "sets": ["isobaths", "buoys"],
         "offshore": ["WHACS_cal", "WHACS"], "cell_km": 2.0,
         "node_statistic": "median", "min_dist2coast_km": 2,
         "min_passes": 20, "hs_min": 1.0}
```

### Grid

- Regular square grid of `cell_km` in a local metric projection (UTM zone of the case
  centre), anchored on the case area. Fixed in space: KaRIn pixel centres move between
  passes (ascending/descending, position in the swath), so the swath grid is not reusable.
- Only cells holding at least one ok node of a configured set are kept: strips of cells
  along each isobath, patches over each polygon, one cell per buoy (close buoys share one).
- `cells.csv`: cell id, centre, polygon, mean mesh depth, nodes per set.

### SWOT per cell and pass (independent of model, MDA and set; built once, cached)

1. Read the KaRIn pixels of the case area over the period (one read), qual 0,
   `dist2coast` >= `min_dist2coast_km`, Hs > 0.
2. Artefact check per pass (nadir screen above) before any binning; a flagged pass is
   dropped for every cell.
3. Bin each pass: a cell takes the pixels whose centre falls inside it (0, 1, rarely 2;
   median if more than one); empty cells have no value for that pass. Keep pixel count.
4. Cache `tmp/swot/{case}_cells_{cell_km}km.zarr` (cell x pass time); rebuilt only when the
   grid, the period or the screen changes.

### Estimate per cell, set and pass

- `reconstruct` at every ok node of the set that lies in a kept cell, interpolated linearly
  to the pass time; the cell value is the `node_statistic` (mean or median) of its nodes,
  with the node count and spread kept.
- Baseline: offshore hindcast at the nearest goal (no propagation).
- One value per set: sets have their own metamodels, so they are scored against the same
  SWOT value and ranked on the cells and passes they share.

### Metrics (reference = SWOT, `bluemath_tk.core.metrics`)

- n, bias, rmse, si, r, slope, on all passes and on SWOT Hs >= `hs_min`.
- Per cell (cells with >= `min_passes`): bias is meaningful, RMSE carries the single-pixel
  KaRIn noise (and its +0.2-0.3 m bias below 1 m Hs). Read RMSE mostly pooled:
- Groups: per isobath, per polygon, per nearest goal, per set, per offshore source.
- Buoys: on the buoy's cell, three series on the same passes: SWOT vs buoy (how far SWOT can
  be trusted there), reconstruction vs SWOT, reconstruction vs buoy. Where SWOT agrees with
  a buoy, the neighbouring cells are credible.
- Coverage: passes per cell; the first ~2 km from the coast are masked, so the 5 m isobath
  and buoys close to shore will be nearly empty (worst on the steep NSW coast): shown as
  missing coverage, not as a score.

### Reconstruction

`reconstruct` over the SWOT months at every ok node in a kept cell (all sets configured,
polygons included), bulk, `wl=0` (CODEC ends in 2018: the tide is missing, it matters at 5 m
in the Netherlands; flag it), best MDA, depth cap as configured, one
`reconstruction_resources` cell first. Count the nodes per case before sizing it (~1 s per
site-year in bulk on the 48-core node; polygons dominate); if too heavy, subsample nodes
inside a cell. The user launches it. The same 2023-2026 store also serves notebook 10 for
buoys with recent data only (Samoa `King_Poloa`, the Belgian buoys).

### Outputs, notebook, portal

- `outputs/swot_validation/`: `cells.csv`, `coverage.csv` (passes per cell or why dropped),
  and per set `<set>/pairs.csv` (cell, time, swot_hs, n_pixels, n_nodes, node spread, nadir,
  flags, each estimate, baseline), `metrics_cells.csv`, `metrics_groups.csv`.
- Template notebook `10b_Validate_SWOT`: config, grid, SWOT cell table, resources,
  reconstruction, metrics, coverage and bias/RMSE maps per set, set ranking, depth
  summaries, scatter; save cell.
- Generic parts in bluemath_tk (`waves.altimetry`: bin swath pixels on a fixed grid per
  pass); HyGloW keeps the grid from the case, node assignment and the JSON layer.
- `publish.py` -> `portal/swot_validation/`; GUI map layer (cells coloured by bias/RMSE).
  `validate.py`, `publish.py`, `hywaves/tests/` and the `CLAUDE.md` reference change
  together (rule 3).

## Order

1. Artefact check in bluemath_tk, tested on several nodes; BlueMath notebooks re-run.
2. Step A (07b section 6) in the three cases.
3. Step B: pixel binning in bluemath_tk; grid, cell table, JSON block, 10b,
   validate/publish/GUI/tests in the template; node counts per case; then the runs.
