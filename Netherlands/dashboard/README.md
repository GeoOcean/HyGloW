# Netherlands dashboard

Every result of the Netherlands case for 2013 in one web app: buoys, offshore hindcasts
(WHACS, WHACS_cal), the HyWaves linear sum (MDA 600, CODEC water level; bulk and spectral),
the hourly SnapWave and SWAN runs with and without ERA5 wind (WHACS_cal only: the 2026-12-02
re-run; the pages built on them offer that source) and their grid maps, the local wind sea (FetchyWaves) and the metamodel plus it, the
metamodel training cases, the satellite calibration and the numerical tests.
Case-only; the public results explorer is `GUI/` (it reads only `portal/`).

```bash
cd Netherlands/dashboard
python build_store.py              # writes store/ (git-ignored)
python app.py --port 8050          # forward the port, open http://localhost:8050
```

`build_store.py --only cube conditions maps` rebuilds parts (`sites`, `offshore`, `cube`,
`wind_only`, `hurrywave`, `fetchywave`, `metamodel_fetchy`, `conditions`, `maps`, `breaking`, `goal_breaking`, `wind_grid`, `metamodel`, `calibration`, `numerical_tests`; `maps` reads
the cube); the metamodel estimates (`mm_*`) are the depth-capped sum, as `reconstruct` returns it, and
`sum_bulk_*` the plain bulk sum (Breaking page only). Rebuild after re-running notebooks 06-08 or the 2013 reconstruction
(`tmp/reconstruct_2013.py`). The wind-only part needs `python wind_only_storms.py build | slurm | postprocess`
first (SnapWave with no boundary waves on the storm hours of `store/storms.csv`). `hurrywave` reads Paulina's HurryWave ERA5 hindcast (`../utils/hurrywave.py`, preliminary) at the buoys with a station within 1 km; it is an estimate like the others, NaN at every other site. `fetchywave` reads the local wind sea (the GreenWaves fetch method, ERA5 wind, no boundary sea) of `inputs/FetchyWaves/series_2013.nc` (delivered 2026-12, README there) at every case site; `metamodel_fetchy` (after it) adds it, in energy, to the metamodel (bulk or spectral, no wind) — the `mm_{bulk,spec}_fetchy_*` estimates, Hs only, as there is no validated rule for a total Tp or direction. The plain energy sum overshoots, so `mm_{bulk,spec}_fetchy_d_*` add it damped x0.65 in Hs (`FETCHY_DAMP`, the best constant on the 2013 buoys: a fit, not physics). How it compares with other joins, and how it would enter the reconstruction: `hywaves/WIND.md` (FetchyWaves section). In the cube, `fetchywave/nodos_mar` counts the sea nodes of the four 2 km grid nodes around each site; below 4 the local sea is low (the Explorer shows it for a site). `breaking` reads `point_dw`,
`point_df`, `point_zs` from every SnapWave dynamic and training case folder (the postprocessing drops them);
`goal_breaking` (after it) recomputes every goal's 2013 contribution (bulk, ~5 min per source on the 48-core node). The dynamic runs are read by model (`sources.py`), whatever
`simulations.model` the case JSON is on. The app reads only
`store/` (and the findings text from this README and `hywaves/WIND.md`). The first
view of each estimate loads it (~1 s); the app keeps it in memory (up to ~8 GB).

The bar shows the pages of the story; the diagnostics (Maps, Calibration, Metamodel, Error budget, Numerical tests) are under More.

| Page | What |
| --- | --- |
| Overview | The case on a map, headline numbers, 2013 timeline (click to open an hour) |
| Explorer | Two estimates at any hour, their difference, wind and goal arrows, play; click a site for its series and skill. The URL keeps the view |
| Compare | Any estimate against any reference over any hours (filters, presets, box selection): metric map, density + QQ, coast × wind direction, per group |
| Maps | The dynamic runs (SnapWave, SWAN) on the whole mesh: set a situation, the most similar hour where every chosen run has a map is shown (the next ones in a list); values or run − reference |
| Wind | What SnapWave's wind adds, by coast and direction, against the buoys; analog hours; wind only on the storm hours (is the wind additive, the damping it needs, maps, a damped wind term left one storm out); non-converged hours |
| Storms | Peaks of every estimate at every buoy per event, series; wind-only test: the estimates without wind ⊕ (plain or damped) a SnapWave run with no boundary waves, only the ERA5 wind (`wind_only_storms.py`, storm hours), against SnapWave with wind and the buoys |
| Breaking | The depth cap of the reconstruction (ceiling of the training cases with the same Tp × depth): the bias it leaves per depth, a storm, a map; folded, other ceilings (highest, p99, per depth band, the 2013 dynamic run as reference), a factor and the shape. Below, why a cap: SnapWave caps the waves at a depth ceiling, the goals alone break less than all together. Folded details: the physics, `point_dw` vs the formula, who breaks per class and site, a storm hour by hour. Dw is the formula on both sides |
| Calibration | The two steps (directional fit and tail map per goal): passes raw / directional / mapped, sector factors, the record's quantiles, the deep-buoy check (1979-2023), the change from the goals to the coast |
| Metamodel | Training cases and their fields, holdout skill vs MDA size, linear-sum metrics |
| Error budget | Spectral metamodel − buoy split into partitions, method, missing wind, model + forcing, per buoy and condition |
| Numerical tests | Decisions, buoy scores and goal-case ratios of `numerical_tests/` |
| Findings | Conclusions so far and a guided tour into the pages |

Code: `build_store.py` (store) from `sources.py` (the case results), `wind_only_storms.py` (the wind-only run),
`breaking.py` (SnapWave's breaking formulas), `data.py` (store access, metrics: reference first),
`figures.py`, `components.py`, `pages/` (one file per page).

## What it shows (first iteration, SnapWave, 2013)

Conclusions only; the numbers are on the pages named (the Findings page links into each).

- **The linear sum works.** The bulk metamodel matches the dynamic run without wind (like
  for like) at every isobath and at the buoys; the method error is a negligible part of
  the error at the buoys (Compare, Error budget).
- **But it is high in the biggest seas near the coast**, most at 5 m and more with
  WHACS_cal: depth-limited breaking does not add linearly, each goal alone breaks less
  than all together. The depth cap (training ceiling for the hour's Tp x depth) removes
  most of it at 5 m and less at 10 m; at 20 m the storm bias left is not breaking. The
  other pages show the plain sum (Breaking).
- **The missing wind is the largest error** at the buoys, and it grows with the sea; with
  wind the dynamic run is the best estimate (Error budget, Wind; numbers and options in
  `hywaves/WIND.md`).
- **What SnapWave's wind adds depends on the sea already there** and on the fetch inside
  the domain: little where WHACS already brings a grown sea from offshore (NW), most with
  wind from land or along the coast (E-S); SW wind adds most in Holland and the Wadden, E
  wind at the outer Belgium-Zeeland sites. At the buoys the run with wind is too high with
  S-SW wind and about right with NW wind: SnapWave grows too much sea along the coast (Wind).
- **A wind term is feasible as a damped wind-only sea.** SnapWave with no boundary waves, only
  the wind, summed in energy overshoots (the wind grows an existing sea less than calm water);
  damped by the share of the sea already there (a curve learned on the other storms) it gives
  back the run with wind. On the metamodel it works at 20 m and adds to the 5 m overshoot
  (Wind: wind-only section; Storms: wind-only test; `hywaves/WIND.md`).
- **Spectral Tp, direction and spreading are poor**, while spectral Hs is fine (Compare,
  Explorer). To check how the summed spectrum gives Tp, Dir, Spr. Spreading is too narrow
  without wind, in the metamodel and the dynamic run.
- **The satellite calibration helps the storm tail** at the buoys and in Xaver; the
  offshore change shrinks towards the coast (Calibration, Storms).
