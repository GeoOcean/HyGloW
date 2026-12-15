# DeltaEbro

A HyGloW case: nearshore waves from an offshore hindcast (the method:
`hywaves/README.md` in the HyGloW repository).

Nearshore waves on the Ebro delta and the coast from Altafulla (Tarragona) to
Alcossebre (Castelló), with a detailed mesh along the delta front (El Fangar to
La Banya). Run with SnapWave; dynamic year 2017 (storm of 19-23 January), with
CODEC water level.

- AoI (`utils/deltaebro_aoi.py`, notebook 01): a coast-normal box, lateral sides
  at Altafulla (155°, 55 km) and Alcossebre (125°, 70 km), offshore side past the
  shelf break; the sea of the box (channels under 400 m closed: the Ebro, harbours)
  + 1 km of land. The Fangar and Alfacs bays are in. Lateral sides are open
  boundary (goals on them, as NewSouthWales).
- Bathymetry (notebook 01, MSL, 1 arc-second): GEBCO 2025 with the GSHHS
  coastline, under EMODnet DTM 2024 (LAT, -0.166 m to MSL from the CODEC tides in
  the AoI), under the ICGC topobathymetric model v2r1 (1 m, surveys 2022-2024, ~50 m
  inland to ~50 m depth, Catalan coast to the Sènia; geoid = MSL; CC BY 4.0; read at
  its 16 m overview, feather 200 m; `inputs/Bathymetry/sources/icgc_batimetria_v2r1/`).
  It covers the whole delta and both bays. South of the Sènia only EMODnet, which
  stops ~60 m from the coast (GEBCO fills that strip).
- Mesh (notebook 02, `utils/deltaebro_mesh.py`): land = the ICGC model (> 0 m, 16 m
  overview) inside its footprint, GSHHS south of the Sènia (GSHHS predates the 2022
  surveys: ~10 km² of today's sea at the river mouth and El Fangar); the sea is then
  split along the ICGC coastline (`sources/icgc_batimetria_v2r1/linia_costa/`), which
  closes the Ebro at its mouth and the La Banya salt pans. Template depth rule, capped
  at 50 m down to 10 m depth and 100 m down to 15 m around the delta, from the root of
  the Fangar spit to the Alfacs mouth, both bays included (zone `DeltaFront`, saved as
  `inputs/AoI_Polygons/DeltaFront_AoI.shp` for the output sites).
- Buoys (notebook 03, `utils/deltaebro_buoys.py`): from GLOBES 1 (Puertos del Estado)
  Tarragona (688 m, 2004-2026) and Costera de Tarragona (15 m, 1992-2026; on the steep
  slope off Cap de Salou, the mesh reads it ~5 m deeper); from the ICATMAR ERDDAP
  (`hebe.icm.csic.es`, CC BY 4.0, recent records only, CSVs in
  `inputs/Observations/sources/icatmar/`) Cap de Tortosa (66 m) and Tarragona (70 m), with
  `VGTPK_WAVE` as Tp (`VTPK_WAVE` is not the peak period: checked against Costera). Searched
  without more: CMEMS in-situ (the same PdE buoys), EMODnet Physics. The XIOM Waverider off
  Cap de Tortosa (1990-2010) is not public (Generalitat / LIM-UPC on request).
- Goals (notebook 04): 5 at 20 km on the box widened 60 km inland (densified so each sector
  opens ~180°), at least 40 km from the mainland coast: 4 offshore, 1 at the outer end of the
  south lateral. Goals nearer the coast (first try) had WHACS at about half the altimeter Hs
  and 07b doubled them into wind seas steeper than breaking; the near-coast ends of the
  laterals take the nearest goals.
- `bounds.wl` [-0.6, 0.75] m (CODEC in the AoI, 2000-2018: -0.48 to +0.52 m).
- Training: bounds from `tmp/set_bounds.py` (WHACS and WHACS_cal at the goals); first 1,000 LHS
  samples per goal, then 1,600 (05 extends the built cases; the first 06 fit is in
  `tmp/06_631cases/`); MDA candidates up to 800. Chains: `tmp/run_chain.sh` (07a-08),
  `tmp/run_extend.sh` (05 extension, 06), `tmp/run_after06.sh` (reconstruction 2017, 08b-10b, 12, publish).
- Known limits at the deep Tarragona buoy (2017): small seas come out too high (the metamodel predicts
  absolute Hs; `hywaves/README.md`, Plan: training sectors and small seas), and the NW offshore-wind sea
  is missing (no wind in the reconstruction). Notebook 12 uses Costera de Tarragona.

## How to run it

1. Fill in `DeltaEbro.json`: replace every `TODO`. Put your area of
   interest (a polygon shapefile) in `inputs/AoI_Polygons/`.
2. Open each notebook **from this folder** and run it top to bottom, in order.
   The first cell of each one says what it needs and what it writes.
3. At any point, `python -m hywaves validate DeltaEbro/` (from the HyGloW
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
python -m hywaves publish DeltaEbro/
```

writes `portal/`, what the HyGloW results portal shows; commit it. To keep a
version before re-running: `python -m hywaves snapshot DeltaEbro/ <tag>`.

## The code

`utils/` is the case layer on top of bluemath_tk, copied from the HyGloW
template; `python -m hywaves update DeltaEbro/` brings it to the latest
template. `.hywaves/manifest.json` records the bluemath_tk version it works
with.
