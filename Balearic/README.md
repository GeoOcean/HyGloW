# Balearic

A HyGloW case: nearshore waves from an offshore hindcast (the method:
`hywaves/README.md` in the HyGloW repository).

Nearshore waves around the whole archipelago (Mallorca, Menorca, Ibiza,
Formentera, Cabrera), with a sandbar-scale mesh at Cala Millor (Mallorca).
Run with SnapWave; dynamic year 2020 (storm Gloria).

- AoI: one closed ring around the islands (`utils/balearic_aoi.py`, notebook
  01): + 20 km (Pitiusas + 30 km), 45 km of sea around Cala Millor, the deep
  buoys inside; boundary at least ~150 m deep.
- Bathymetry (notebook 01, MSL, 1 arc-second): GEBCO 2025 with the GSHHS
  coastline, under EMODnet DTM 2024 (LAT, -0.157 m to MSL from the CODEC tides),
  under the SOCIB Cala Millor survey of 2023-06-15
  ([doi:10.5281/zenodo.20379067](https://doi.org/10.5281/zenodo.20379067)).
  The SOCIB surveys of 2023-10 to 2024-10 (and 2011-05) read 12-17 % shallow
  below 4 m while the dry beach does not move: not used.
- Mesh (notebook 02, `utils/balearic_mesh.py`): the AoI minus the GSHHS land
  (islands >= 0.1 km² as holes), the template's depth rule (100-1000 m), capped at
  20 m in the Cala Millor bay (to ~15 m depth, `inputs/AoI_Polygons/CalaMillor_AoI.shp`)
  and 50 m from Sa Coma to Costa dels Pins: 170,625 nodes. Node elevation bilinear
  from the merged raster.
- Buoys (notebook 03, `utils/balearic_buoys.py`): Puertos del Estado Dragonera,
  Capdepera, Mahón from GLOBES 1 (`/lustre/geocean/DATA/GLOBES`, to 2026-08; the same
  data as PORTUS hour by hour, plus the buoy depth; non-commercial, not redistributed)
  and the SOCIB Cala Millor AWAC (2011-2025,
  [doi:10.5281/zenodo.17988245](https://doi.org/10.5281/zenodo.17988245)): `hs`, `tp`,
  `dir` only (peak spreading kept as `spr_peak`, not compared); no spectra. Depths 141,
  48 and 300 m (mesh 138.7, 42.3, 305.4); the AWAC's unknown (mesh 18 m).
- Output sites: isobaths 5-50 m (`smooth_m` 100 m, pieces >= 1 km, every 2 km: the
  template's 1 km smoothing erases the 5-10 m isobaths of steep coasts), the buoys and
  the Cala Millor polygon at `fraction` 0.25 (set `calamillor`). The 5 m sites sit
  within one coastal element (mesh depth median ~4 m; many can dry): resolved only at
  Cala Millor. Spectra only at buoys (`save_spectra: false`; 11 asks for them).
- Goals (notebook 04): 20 on the ring, `min_spacing_m` 30 km (30-58 km apart; 40 km
  gives 15 and only 3 on Cala Millor's NE-S exposure), UTM 31N; nearest WHACS node
  within ~7 km of every goal. Sectors 174-209° wide, all facing out of the ring (no
  overrides). The hindcast crop needs the world land clipped to the box (bluemath_tk
  `prepare_case_hindcasts`).
- `bounds.wl` [-0.6, 0.75] m (CODEC around the islands: -0.48 to +0.53 m). `hs`, `tp`
  and `max_steepness` from the hindcast (`tmp/set_bounds.py`, below).
- Environment: notebooks 01 and 03 run with `GDAL_DATA` set (CLAUDE.md); 02 and
  ad-hoc scripts import `pyogrio` before `bluemesh2d`/`rasterio` instead.
- Long runs (`tmp/`, logs in `logs/`; launch with `setsid nohup <script> > logs/<name>.log
  2>&1 < /dev/null &`, an empty SLURM queue for part 2): `run_07a.sh` (07a);
  `run_night.sh` (waits for 07a, then 07b, the 07c water level cells, `bounds_check.py`
  on `WHACS` and `WHACS_cal`); `run_night2.sh` (after it: `set_bounds.py`, 05 cases via
  `run_05.py`, 08 dynamic 2020 via `run_08.py`, `WHACS_cal`, no wind, `wl` 0 as CODEC
  ends 2018; stops before 06).
- Calibration (07b): `WHACS_cal` per goal; goal 11 (east of Cala Millor, sheltered by
  Menorca) with a 15 km altimeter circle (`satellite.radius_km_by_goal`): at 50 km its
  passes reach the open sea and the fit overshot (SWOT section 6). `tmp/run_06.sh` fits 06
  (at most 75 % of the machine) after the 05 postprocess.
- MDA 800 for every set (06 sweep, 50-800: the isobaths, the buoys and the bay directions still
  improve at 800; only 79 holdout cases per goal at that size). `tmp/run_after06.sh` (no SLURM):
  reconstruction 2020 (`reconstruct_2020.py`: every set, bulk and spectral, `WHACS_cal`, `wl` 0;
  workers follow the free cores, at most 75 %), then 08b, 09a, 09b, 10a over 2019-2026 with `wl` 0
  (`run_10a_period.py` -> `10a_Validate_Buoys_2019-2026.ipynb`, in the book), 10a over 2011-2018 with CODEC, 10b, 12. 11 is not
  run: no buoy gives spectra. 10a section 8 scores the AWAC per sector of the offshore direction
  (`balearic_buoys.hs_by_offshore_sector`; Known limit below); 12 uses the AWAC as its buoy.
- Known limit (2026-12-14, 2020 dynamic run vs the Cala Millor AWAC): with the offshore sea
  from SW or W (offshore winds on Mallorca's SE coast, a quarter of 2020) SnapWave carries the
  boundary sea along the SE coast and around Punta de n'Amer into the bay, arriving from the SW,
  several times what the AWAC measures. It is SnapWave, not the method: SWAN on the same mesh with
  the same boundary and no wind (`tmp/swan_test.py`, 14 hours: Gloria and three SW days) gives the
  AWAC's height and keeps the bay in the lee, and agrees with SnapWave in Gloria. ERA5 wind changes
  neither model much (`tmp/wind_test.py` for SnapWave, deleted; SWAN wind-on in `tmp/swan_test/`).
  The metamodel learns SnapWave and the sum inherits part of the excess: less than the dynamic
  run, for energetic seas from the SW (from the W it reads right). Averaged over all SW hours the
  excess is small, most being calm (10a section 8 splits the AWAC by offshore direction). Other directions and storms agree with the AWAC.
  The calibration also raises calm seas (more than doubles Hs below ~0.3 m, slightly above the
  deep buoys).
- Sum below the dynamic run (09b, 2026-12-15): not the GPs and not the linear sum. `tmp/linearity_test.py`
  (25 hours of 2020, 20 single-goal SnapWave runs each, no GP): the exact sum of all goals equals the
  dynamic run (breaking aside at 5 m and in the bay), and the exact sum of only the goals whose offshore
  direction is inside their `angles` matches the GP sum. The reconstruction drops a goal-hour outside
  its sector (`valid_timesteps`; no training there), but on this ring such seas still put energy in
  (spreading, along the boundary), a large part of the nearshore energy in SW seas. Dropping it also
  hides SnapWave's SW leak at Cala Millor (Known limit). SWAN as referee (`tmp/linearity_swan.py`, 15 of
  the same single-goal cases): within ~30° past the sector edge SWAN also lets part of the sea in
  (spreading, the ring's curvature), beyond that next to nothing, while SnapWave still lets in a fair
  share: the drop is right far outside the sector and loses real energy just outside it. Few cases per
  band (noisy). Open: training sectors widened by a margin (decision pending).
- Validation as it stands (2026-12-15, MDA 800, sectors as in 04; 10a 2011-2018 and 2019-2026, 10b):
  at the three deep buoys the `WHACS_cal` sum is unbiased and beats or matches the offshore node; at the
  AWAC it is high under S-SW offshore seas (10a section 8). Against SWOT KaRIn the sum is low on the
  isobaths, more so in shallower cells and in seas above 1 m, while the offshore baseline is high: the
  sum has the better scatter and correlation. The low bias fits the out-of-sector energy the
  reconstruction drops (above); `WHACS_cal` beats `WHACS` throughout. The same reading closes 09b,
  10a and 10b (a closing markdown cell; `run_10a_period.py` rewrites the 2019-2026 copy without it).
- Published 2026-12-15 with SnapWave, kept as the snapshot `portal_snapwave/` (its outputs and
  notebooks in `tmp/outputs_snapwave/`, `tmp/notebooks_snapwave/`). The AWAC per-sector table
  (`outputs/buoy_validation/CalaMillor_AWAC_by_sector_*.csv`) is in the book (10a section 8), not a
  portal layer.
- **SWAN version (2026-12-21, the current `portal/`; `simulations.model = "swan"`)**: the same
  cases, sectors, calibration and MDA 800 as SnapWave; only `tp` is predicted (PCA + GP) instead of
  `"raw"`. Chains `tmp/run_swan.sh` and `tmp/run_swan_resume.sh` (the training cases >= 10000 re-run
  after the `PROJECT` number fix); comparison `tmp/compare_swan_snapwave.py` ->
  `logs/swan_vs_snapwave.txt`. SWAN keeps Cala Millor in the lee (the Known limit above is gone) and
  its sum matches its own dynamic run except at Mahón, where the energy past goal 10's sector edge is
  real (`tmp/mahon_check.py`). Every third hour of 2020 scores the buoys like the full year. SWAN
  reads lower than SnapWave and SWOT on the isobaths (no wind sea: `tmp/run_swan_wind.py`, ERA5 wind
  on 320 hours of 2020, closes the AWAC deficit under N-W seas, not at the deep buoys). Depth cap:
  the boundary-Tp bands hold with SWAN (`tmp/cap_consistency.py`). Both versions are in the GUI
  dropdown. Snapshot `portal/` before re-publishing a retrained case.
- Training bounds (`tmp/set_bounds.py`, from `WHACS` and `WHACS_cal` at the goals,
  1979-2026): `hs` to 1.05 x the largest Hs (0.5 m steps); `tp` from the 0.1 % to the
  99.99 % quantile (0.5 / 1 s steps, 1-25 s); `max_steepness` = the steepest storm hour
  (Hs above each goal's 99th percentile) in 0.01 steps within 0.06-0.08; `wl` widened
  only if CODEC at the goals +- 0.1 m leaves it; `spr` [1, 55].

## How to run it

1. Fill in `Balearic.json`: replace every `TODO`. Put your area of
   interest (a polygon shapefile) in `inputs/AoI_Polygons/`.
2. Open each notebook **from this folder** and run it top to bottom, in order.
   The first cell of each one says what it needs and what it writes.
3. At any point, `python -m hywaves validate Balearic/` (from the HyGloW
   folder) lists what is still missing.

| | Notebook | Does | Needs in the JSON |
| --- | --- | --- | --- |
| 01 | `01_Generate_tiff_from_GEBCO` | Bathymetry of the area (GEBCO, optionally merged with better local sources) | `paths` |
| 02 | `02_Create_mesh_by_bluemesh2d` | Model mesh | `paths.mesh_file` (= `simulations.<model>.grid_file`) |
| 03 | `03_Generate_Observations_Configuration` | Buoys, and the output sites on the mesh | `onshore_waves`, `simulations.output_sites_config` |
| 04 | `04_Select_Goals_by_Hindcasts` | Goals (offshore points) and their sectors | `simulations.goals_file` |
| 05 | `05_Metamodel_Cases_Generation` | Training cases per goal (model runs) | `simulations` (`model`, `bounds`, `num_samples_per_goal`) |
| 06 | `06_Validate_Metamodel` | Fit the metamodel, holdout check | `metamodel` |
| 07a | `07a_Offshore_WHACS` **or** `07a_Offshore_ERA5` | Offshore waves at the goals (WHACS: read from a local copy of the global archive, `offshore_waves[].archive`: download it or ask GeoOcean, root README; ERA5: partition Tm-1,0 -> Tp) | `offshore_waves` |
| 07b | `07b_Satellite_Calibration` | *Optional:* check and calibrate them (IMOS); section 6 checks both against SWOT KaRIn | `satellite`, `swot` |
| 07c | `07c_Water_Level_and_Wind` | *Optional:* CODEC water level at the goals and ERA5 wind for the dynamic runs | `forcing` |
| 08 | `08_Dynamic_Cases_Generation` | Reference runs, every hour, all goals; one folder per forcing (`<dynamic_cases>_<offshore>_wind-<on|off>`) | `forcing` (optional) |
| 08b | `08b_Storm_Maps` | Largest storms: metamodel (bulk, spectral) and dynamic runs (`dynamic_runs`: the 08 run, optionally other builds or SWAN) against the buoys, maps of the storm hour (Hs, direction), and the dynamic runs against `reference_run` | |
| 09a | `09a_Breaking` | *SnapWave:* breaking ceiling of the training cases per site against the local steepness: the check of the Tp-band cap (`depth_cap`) | |
| 09b | `09b_Validate_Linear_Summation` | Reconstruction vs reference runs | `metamodel.reconstruction` (`variables`: wavespectra stats of the summed spectrum, e.g. `tm01`; `save_spectra`, `depth_cap`: cap Hs at the training ceiling for the hour's Tp x depth; needs the `tp` stat) |
| 10a | `10a_Validate_Buoys` | Everything vs the buoys | `metamodel.validation.metrics_variables` (predicted variables or reconstruction stats) |
| 10b | `10b_Validate_SWOT` | Reconstruction vs SWOT KaRIn on a 2 km grid over the output sites, per set (2023-07 on; screened with the SWOT nadir) | `swot` |
| 11 | `11_Validate_Spectra` | Spectra at the buoys | |
| 12 | `12_Final_Plots` | Figures for the results portal | |

The wave model (`simulations.model`: `"snapwave"` or `"swan"`) is needed from
05 on, on your PATH or through SLURM (`simulations.<model>.slurm`).

SnapWave is forced along the mesh outline through the goals. By default that
boundary ends at the corners where the lateral sides meet the coast (goals on the
offshore side only); with `simulations.snapwave.coast_depth` (m) it follows the
outline from the goals until that depth, for goals that also sit on the lateral
sides or a mesh built elsewhere.

## Share it

```bash
python -m hywaves publish Balearic/
```

writes `portal/`, what the HyGloW results portal shows; commit it. To keep a
version before re-running: `python -m hywaves snapshot Balearic/ <tag>`.

## The code

`utils/` is the case layer on top of bluemath_tk, copied from the HyGloW
template; `python -m hywaves update Balearic/` brings it to the latest
template. `.hywaves/manifest.json` records the bluemath_tk version it works
with.
