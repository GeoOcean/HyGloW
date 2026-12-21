# Okinawa

A HyGloW case: nearshore waves from an offshore hindcast (the method:
`hywaves/README.md` in the HyGloW repository).

Target area: Okinawa Prefecture island groups — Okinawa Island (incl. the
Kunigami north arm), the Kerama islands, Ie- and Izena-jima and the Kume
Islands. Validation: the two NOWPHAS fixed directional gauges (Naha Port and
Nakagusuku Bay Port, DWDM, 1973–2024). There are **no buoys** in the area —
these two gauges are the observations.

## Case status (2026-12-21)

### Inputs

| Piece | File | How it was made |
| --- | --- | --- |
| AoI (592 km ring, deep water only on the boundary) | `inputs/AoI_Polygons/Okinawa_AoI.shp` | `tmp/make_domain.py` (ring logic: `utils/okinawa_aoi.py`, drawn from GSHHS 25 km out) |
| Land: OSM coastline | `inputs/Coastline/Okinawa_land_osm.gpkg` (+ the Overpass download `osm_coastline_raw.json`, ODbL) | `tmp/make_coastline.py` |
| Topobathy, 1 arc-second | `inputs/Bathymetry/Okinawa_topobathy_1s.tiff` (+ `_source.tiff`) | `tmp/make_domain.py`: GEBCO 2026 + OSM land (land ≥ +0.5 m, sea ≤ −0.5 m) |
| Goals (14, on the 5 km inner ring, snapped to WHACS/CODEC) | `inputs/Goals/Okinawa_Goals.json` + `.gpkg` | `tmp/make_goals.py`, figure `tmp/goals.png` |
| Offshore waves, WHACS 1979–2026 | `inputs/WHACS/processed/Okinawa_WHACS_goal.zarr` | `tmp/make_whacs.py` (CSIRO archive) |
| Water level, CODEC/GTSM 1979–2018 | `inputs/CODEC/processed/Okinawa_CODEC_goal.zarr` | `tmp/make_codec.py` |
| Mesh | `inputs/GRID/Okinawa_mesh.nc` | `tmp/make_mesh.py` (bluemesh2d; ~40 min), figure `tmp/mesh.png` |
| Gauges | `inputs/Observations/` | notebook 03 (`utils/okinawa_gauges.py`) |

Mesh sizing (`utils/okinawa_mesh.py` + `tmp/make_mesh.py`, budget ≤ 300k
nodes): 40 m over the reef flat/bay (the zones clipped to depth > −25 m),
120 m bands in the strait in front of Naha and Nakagusuku Bay, depth rule
250 m (coast) to 2500 m (Okinawa Trough).

### Data decisions (review 2026-12-21, scripts in `tmp/data_check/`)

- **Bathymetry**: GEBCO 2026 only (J-EGG500 is a 500 m grid and its JODC
  page is 404). GEBCO's source map: 0–20 m mostly measured (the reef flats and
  bays: satellite-derived or national data), 20–200 m mostly interpolated
  (e.g. west of Naha); 15″ cells smear the fringing reef edge. Deeper than
  200 m GEBCO matches GMRT multibeam. The reef edge is the weakest input.
- **Coastline: OSM, not GSHHS**. GSHHS misses the reclamations of the last
  decades (Naha airport second runway, Naha / Urasoe ports, Itoman, Kin Bay,
  Awase: 1–3 km), which were sea in the first mesh (`tmp/gshhs_version/`).
- **Gauges** (NOWPHAS DWDM, GLOBES 1, UTC, 2-hourly, 1973–2024): `hs` is H1/3,
  no Tp/Tm/spreading/spectra, the main direction in about half the records:
  10a compares Hs; 11 does not apply. Naha's stated depth (51 m) is ~10 m
  deeper than GEBCO at its position (interpolated there, or the coordinates
  are in another datum); Nakagusuku agrees. The gauge/WHACS ratio is steady
  1979–2024 (no instrument steps); Naha is partly sheltered.
- **Offshore**: WHACS complete, typhoon peaks real (Man-yi 2007, Neoguri 2014,
  ...); CODEC −1.4 to +1.6 m, a few isolated missing hours.
- **No ERA5, no wind** (DestinE hub refusing requests; case decision).
  `tmp/make_era5.py` + `tmp/run_era5.sh` are ready.
- **CODEC ends 2018**: the dynamic run and `wl="forcing"` stop there; 10a
  2019–2024 uses `wl = 0`.

### Runs

SnapWave, WHACS_cal (07b), 1,600 samples per goal, MDA up to 800, 08 in 2018
(typhoons Jongdari, Trami, Kong-rey; both gauges nearly complete), CODEC water
level. Chains (logs in `logs/`):

1. `tmp/run_chain.sh`: 03 → 07b (cluster copies of the IMOS/SWOT stores, JSON
   restored after) → `tmp/set_bounds.py` → 05 (SLURM) → postprocess → 08
   submit → 06 (75 % of the login node) → 08 postprocess.
2. `tmp/run_after06.sh`: reconstruction 2018 → 08b, 09a, 09b → 10a 2019–2024
   (`wl = 0`, `tmp/run_10a_period.py`) and 1979–2018 → 10b → 12 → publish.

Both chains done and published on 2026-12-21 (`portal/`). Known limits: Naha
reads high in small seas under E/SE offshore seas (SnapWave's lee excess, as at
Balearic's Cala Millor AWAC); dynamic-run sites shallower than ~2 m in the mesh
reach unphysical Hs/h in typhoons (SnapWave stored energy; the depth cap corrects
the reconstruction).

`python -m hywaves validate Okinawa/` (from the HyGloW root) lists what is
still missing at any point.

## How to run it

1. Fill in `Okinawa.json`: replace every `TODO`. Put your area of
   interest (a polygon shapefile) in `inputs/AoI_Polygons/`.
2. Open each notebook **from this folder** and run it top to bottom, in order.
   The first cell of each one says what it needs and what it writes.
3. At any point, `python -m hywaves validate Okinawa/` (from the HyGloW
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
python -m hywaves publish Okinawa/
```

writes `portal/`, what the HyGloW results portal shows; commit it. To keep a
version before re-running: `python -m hywaves snapshot Okinawa/ <tag>`.

## The code

`utils/` is the case layer on top of bluemath_tk, copied from the HyGloW
template; `python -m hywaves update Okinawa/` brings it to the latest
template. `.hywaves/manifest.json` records the bluemath_tk version it works
with.
