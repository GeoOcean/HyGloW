# Okinawa

A HyGloW case: nearshore waves from an offshore hindcast (the method:
`hywaves/README.md` in the HyGloW repository).

Target area: Okinawa Prefecture island groups — Okinawa Island (incl. the
Kunigami north arm), the Kerama islands, Ie- and Izena-jima and the Kume
Islands. Validation: the two NOWPHAS fixed directional gauges (Naha Port and
Nakagusuku Bay Port, DWDM, 1973–2024). There are **no buoys** in the area —
these two gauges are the observations.

## Case status (2026-12-18) and next steps

### What exists

| Piece | File | How it was made |
| --- | --- | --- |
| AoI (592 km ring, deep water only on the boundary) | `inputs/AoI_Polygons/Okinawa_AoI.shp` | `tmp/make_domain.py` (ring logic: `utils/okinawa_aoi.py`) |
| Topobathy, 1 arc-second, 30 m | `inputs/Bathymetry/Okinawa_topobathy_1s.tiff` (+ `_source.tiff`) | `tmp/make_domain.py`: GEBCO 2026 + GSHHS L1 coastline (land ≥ +0.5 m, sea ≤ −0.5 m) |
| Goals (14, on the 5 km inner ring, snapped to WHACS/CODEC) | `inputs/Goals/Okinawa_Goals.json` + `.gpkg` | `tmp/make_goals.py`, figure `tmp/goals.png` |
| Offshore waves, WHACS 1979–2026 | `inputs/WHACS/processed/Okinawa_WHACS_goal.zarr` | `tmp/make_whacs.py` (CSIRO archive `/lustre/geocean/DATA/CSIRO/WHACS/global-smc`) |
| Water level, CODEC/GTSM 1979–2018 | `inputs/CODEC/processed/Okinawa_CODEC_goal.zarr` | `tmp/make_codec.py` |
| Mesh (~205k nodes, 406k triangles) | `inputs/GRID/Okinawa_mesh.nc` | `tmp/make_mesh.py` (bluemesh2d, recipe of Balearic 02) |

Mesh sizing (`utils/okinawa_mesh.py` + `tmp/make_mesh.py`, budget ≤ 300k
nodes): 40 m over the reef flat/bay (the zones clipped to depth > −25 m),
120 m bands in the strait in front of Naha and Nakagusuku Bay, depth rule
250 m (coast) to 2500 m (Okinawa Trough).

### Data decisions

- **Bathymetry**: GEBCO 2026 + GSHHS full-resolution coastlines. J-EGG500 was
  considered and dropped: 500 m grid (no gain over GEBCO for the nearshore),
  and the JODC file page is 404 (site reorganization).
- **No ERA5**: the DestinE hub (`data.earthdatahub.destine.eu`) was refusing
  authenticated requests (server-side). `tmp/make_era5.py` +
  `tmp/run_era5.sh` are ready if it comes back; the case JSON has no ERA5
  entry, so nothing waits on it.
- **No wind** in the dynamic runs (wave-only forcing), per case decision.
  Re-add later with `forcing.wind` (ERA5 via the EDH key in `~/.netrc`).
- **CODEC ends 2018** → the dynamic runs / `wl="forcing"` reconstruction are
  limited to 1979–2018 (WHACS itself goes to 2026).

### Next steps (in order)

1. **Mesh** ✅ done (2026-12-18): `inputs/GRID/Okinawa_mesh.nc` (205,578
   nodes, 405,879 triangles; median −23.5 m, 1.4 % dry nodes) and
   `tmp/mesh.png` — check the figure: 40 m flat zones hugging the reef,
   120 m bands, coarse deep cells. Rebuild: `PYTHONPATH=. python
   tmp/make_mesh.py` (~40 min); regenerate only the figure: `PYTHONPATH=.
   python tmp/plot_mesh.py`.
2. **03 · Observations**: edit the observations dict of
   `03_Generate_Observations_Configuration.ipynb` with the two NOWPHAS gauges
   (from `ExploreJapan/stations.csv`, rows 63–64):
   - `Naha Port`: 127.6478, 26.2581, depth 51 m, recording 1973–2024 (type `validation`/`waves`)
   - `Nakagusuku Bay Port`: 127.9653, 26.2422, depth 42.6 m, recording 1973–2024
   Save to `inputs/Observations/Okinawa_observations.json` (the JSON key
   `onshore_waves` already points at it), then run the output-sites part:
   isobaths 5/10/20/50 m per `simulations.output_sites_config` (the two gauge
   sites are included via `include_buoys: true`).
3. **05 · Metamodel cases**: `05_Metamodel_Cases_Generation.ipynb` — 14 goals
   × 1000 samples (`simulations.num_samples_per_goal`), SnapWave
   (`simulations.model`, SLURM setup in `simulations.snapwave.slurm`; check
   the module load first with `srun -n1 --pty bash -ic 'module load
   snapwave/b663c81-wind2; which snapwave'`).
4. **06 · Metamodel**: fit per goal (`metamodel` section: MDA candidates
   50–450 min, PCA on hs/dir/spr), holdout check.
5. **08 · Dynamic cases**: hourly reference runs with WHACS waves + CODEC
   water level, no wind (`forcing` section) → period 1979–2018.
6. **08b · Storm maps**, **09a · Breaking**, **09b · Linearity** of the
   reconstruction.
7. **10a · Validate vs the gauges** (`metamodel.validation.metrics_variables`),
   **10b · Validate vs SWOT** (`swot` section; IMOS nadir screening),
   **11 · Spectra**, **12 · Final plots** (`python -m hywaves publish Okinawa/`).
8. Optional: **07b · Satellite calibration** (IMOS altimeter,
   `satellite` section) if the WHACS offshore bias looks off.

### Logs and rebuild

All runners print to a log in `/tmp` (pattern: `nohup ... > /tmp/<name>.log
2>&1 &`); they are idempotent — re-running overwrites the outputs.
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
