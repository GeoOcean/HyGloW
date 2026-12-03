# __CASE_NAME__

A HyGloW case: nearshore waves from an offshore hindcast (the method:
`hywaves/README.md` in the HyGloW repository).

## How to run it

1. Fill in `__CASE_NAME__.json`: replace every `TODO`. Put your area of
   interest (a polygon shapefile) in `inputs/AoI_Polygons/`.
2. Open each notebook **from this folder** and run it top to bottom, in order.
   The first cell of each one says what it needs and what it writes.
3. At any point, `python -m hywaves validate __CASE_NAME__/` (from the HyGloW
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
python -m hywaves publish __CASE_NAME__/
```

writes `portal/`, what the HyGloW results portal shows; commit it. To keep a
version before re-running: `python -m hywaves snapshot __CASE_NAME__/ <tag>`.

## The code

`utils/` is the case layer on top of bluemath_tk, copied from the HyGloW
template; `python -m hywaves update __CASE_NAME__/` brings it to the latest
template. `.hywaves/manifest.json` records the bluemath_tk version it works
with.
