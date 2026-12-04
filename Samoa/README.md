# Samoa

Nearshore waves around Savai'i, Upolu and Tutuila from the WHACS offshore
hindcast, satellite-calibrated (method: [`hywaves/README.md`](../hywaves/README.md)).
Run with SnapWave; dynamic runs forced with CODEC water level and ERA5 wind.

- 16 goals on a closed ring around the islands; 1500 training cases each
  (Hs up to 14.5 m for cyclones Ofa 1990 and Val 1991, Tp up to 25 s for the long Pacific
  swells, direction, spreading, water level).
- Bathymetry: GEBCO 2026 + the Samoa project bathymetry (Upolu, Savai'i) + NOAA
  Pago Pago 3" and Tutuila 1/3" DEMs (MHW -> MSL), merged at 1 arc-second
  (notebook 01). The mesh (2026-07) keeps its geometry; its node depths come
  from that raster (notebook 02).
- Buoys with data: CDIP 189 Aunu'u (two mooring sites, 2014 onwards; in 2018, 7692 of 8760
  hours, gap 15 Apr-29 May), CDIP 273 King Poloa (2024 onwards) and four USGS wave ADCPs at
  18-20 m off north Tutuila, Feb-Jul 2015 (`utils/usgs_adcp.py`: Hs and peak period only; the
  mesh puts them at 24-29 m). Nothing on Upolu or Savai'i (searched 2026-12; notebook 03).
- Output sites on the 5, 10, 20 and 50 m isobaths, the Apia area, and the buoys.
- `numerical_tests/`: why the linear sum is high against the dynamic run here
  (SnapWave forces the boundary with one direction; broad bulk spreads; breaking).

## Notebooks

Run from this folder, in order. Re-run with the current setup: `tmp/run_chain.sh`, launched
with an empty SLURM queue (`setsid nohup bash tmp/run_chain.sh > logs/chain.log 2>&1 < /dev/null &`;
last launched 2026-12-03 19:51 with the ADCP sites; the earlier 05 and 08 of that day are
`*_pre-usgs`). It keeps the 2026-11-16 run as `*_2026-11-16` / `outputs_2026-11-16/`, then runs 05 -> 06 || 08 (2018, `WHACS_cal`, wind off) -> the 2018 reconstruction -> 09a, 09b, 10a, 11,
12 -> 08b -> 08 with wind on (last). 10b is launched by hand. Buoys after CODEC (2019-2026, Aunu'u 2
and King Poloa): `PYTHONPATH=. python tmp/run_10a_period.py 2019-01-01 2026-01-31 0` (10a with
`wl = 0` into `logs/`, its own summary), then 10a again so the published figures are the main
period's; `tmp/run_after_10b.sh` does both and publishes.

| | Notebook | Does |
| --- | --- | --- |
| 01 | `01_Generate_tiff_from_GEBCO` | Merged topobathy raster (GEBCO 2026 + local sources) |
| 02 | `02_Create_mesh_by_bluemesh2d` | Mesh (2026-07) and its node depths from the merged raster |
| 03 | `03_Generate_Observations_Configuration` | Buoys (CDIP hourly records) and output sites |
| 04 | `04_Select_Goals_by_Hindcasts` | Goals and sectors (with manual direction overrides) |
| 05 | `05_Metamodel_Cases_Generation` | Training cases |
| 06 | `06_Validate_Metamodel` | Fit and holdout check |
| 07a | `07a_Offshore_WHACS` | WHACS at the goals (spurious Tp cleaned) |
| 07b | `07b_Satellite_Calibration` | IMOS calibration -> `WHACS_cal`; section 6: vs SWOT KaRIn |
| 07c | `07c_Water_Level_and_Wind` | CODEC water level at the goals, ERA5 wind |
| 08 | `08_Dynamic_Cases_Generation` | Hourly reference runs (2018: CODEC and Aunu'u) |
| 09a | `09a_Breaking` | Breaking ceiling of the training cases against the local steepness: the check of the Tp-band cap |
| 09b-12 | validation and figures | Reconstruction vs reference runs, buoys, spectra, portal figures |
| 10b | `10b_Validate_SWOT` | Reconstruction vs SWOT KaRIn on 2 km cells, sets `isobaths`, `buoys`, `apia` (many reef cells fail the nadir check) |

## JSON keys

`paths` (AoI, merged raster, mesh), `onshore_waves`, `offshore_waves`
(`WHACS`, `WHACS_cal`), `satellite` (IMOS), `swot` (SWOT KaRIn validation), `forcing` (ERA5 wind, CODEC water
level), `simulations` (SnapWave; `bounds`: Hs to 14.5 m, Tp 2-25 s, water level -1 to 1.25 m
from CODEC), `metamodel` (sets `buoys`, `isobaths`, `apia`).
