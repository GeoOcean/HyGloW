# NorthCarolina

Nearshore waves along the North Carolina coast, from Long Bay to Virginia Beach
(Capes Fear, Lookout and Hatteras), from the WHACS offshore hindcast (method:
[`hywaves/README.md`](../hywaves/README.md)). Run with SnapWave on a mesh delivered
with the ShoreShop work (`inputs/delivery_2026-11-15/`).

- **Mesh**: delivered, not built here (242,110 nodes, about 80 m at the shore, sounds
  closed, flattened at about 100 m offshore; `nc_mesh/` holds the scripts that built it
  from a 3 arc-second DEM, which was not delivered). Its vertical datum is the DEM's.
- **Bathymetry raster**: GEBCO 2026 with the mesh depths on top, 3 arc-seconds, so the
  isobaths are the ones the model sees.
- **Open boundary**: the west, offshore and north sides of the mesh, from coast to
  coast (`simulations.snapwave.coast_depth`). 14 goals along it, lateral sides included;
  the two at the coast ends were dropped (shallow).
- **Output sites**: the 8 m isobath every 250 m (set `transects`, the line of the
  delivered `nc_obs_8m.txt`), the 5, 10, 20 and 50 m isobaths (set `isobaths`) and 19
  NDBC buoys (set `buoys`).
- **Buoys**: hourly Hs, Tp and direction from the ShoreShop NDBC tables
  (`utils/shoreshop_buoys.py`), no spreading. Tp and direction are NDBC's `DPD` and
  `MWD`: the peak period and the mean direction of the peak-period band, not the mean over
  the whole spectrum that SnapWave (`thetam`, labelled peak in its netCDF) and HyWaves give.
  The hourly values are plain means of the 10-30 min records, directions included: across
  North they average to the south (~0.1 % of hours flagged in 2018; dropping them changes
  the direction RMSE by 0.5°, kept as is). Ten of them are CDIP stations, whose
  spreading and spectra are still to be downloaded (notebook 11 waits for them).
- **Reference in the delivery**: `snapwave_NC_his.nc`, a daily SnapWave run 1985-2023
  forced with ERA5 at the 8 m points, to compare the reconstruction against.
- **Dynamic year**: 2018 (inside CODEC; Hurricane Florence in September).
- **Checked against Dano's run** (2026-11-16, `tmp/dano_check/`: `build.py`, `run*.sh`,
  `compare.py`; two days of 2018, Florence and a median day). His input rerun with the
  wind1 build reproduces his output exactly. Our setup comes out lower in Hs, and almost
  all of it is two deliberate choices: the wind2 build (each boundary point keeps its own
  direction; largest locally, where the boundary directions differ) and full convergence
  (`niter` 200 + `upwindref`; his `crit` 0.01 stops early and the median day does not
  converge). The enclosure changes nothing and `dtheta` 9 -> 10 almost nothing; forcing
  the 14 goals instead of his 24 support points is unbiased on average, with local
  differences.

- **Offshore**: WHACS at the goals 1979 to 2026-01 and its per-goal satellite calibration (`WHACS_cal`),
  CODEC water level to 2018. Training bounds from them: Hs to 17 m (Hurricane Isabel,
  2003), steepness to 0.07 (the calibrated storms are steeper than 0.06), water level
  -1.25 to 2.25 m. On the deep buoys the calibration does not clearly improve the storm
  tail (07b, section 5): check before choosing the offshore source.

## How the case was built (history)

1. **Setup (to 2026-11-16).** Mesh and reference run from the ShoreShop delivery; raster
   GEBCO 2026 + mesh depths (01, 02); NDBC buoys and output sites (03); 14 goals along the
   open boundary (04). Dano's setup checked on two days of 2018 (`tmp/dano_check/`, above).
2. **Training (2026-11-16).** 14,770 SnapWave cases (05) on bounds from WHACS and CODEC at
   the goals (Hs to Isabel's 17 m, steepness to 0.07, water level -1.25 to 2.25 m).
3. **Offshore.** WHACS at the goals 1979 to 2026-01 from the CSIRO archive (07a), its
   per-goal satellite calibration `WHACS_cal` (07b), CODEC water level to 2018 (07c).
4. **Migration to hywaves 0.19 and first full chain (2026-12-05).** The MDA 800 holdout
   failed on a near-singular GP covariance (fixed in bluemath_tk: prediction with the fit's
   Cholesky jitter). Then 06, 08 (2018 hourly), the 2018 reconstruction, 08b, 09a, 09b,
   10a, 10b, 12; published (`portal/`).
5. **Comparison with the delivered run (2026-12-08 to 12-11).** 13a-13d (`utils/delivery.py`)
   and the 2018 dynamic run with ERA5 wind (13c). Problems found on the way, all fixed: the
   WORK metadata target filled up on 2026-12-09 (admins grew it; the wind-on run cut at
   2018-05-13 was resumed; reconstructions now keep no spectra, `save_spectra=False`); the
   delivered run is empty in January 1997 and its boundary has `-999999` there at 7 points
   (both dropped); 13c first scored wind on and off on different hours (now the same).
6. **ERA5 (2026-12-11).** ERA5 waves at the goals (07a_Offshore_ERA5, 1979-2023, bulk and
   partitions) and HyWaves on bulk ERA5 for 2018 (`tmp/reconstruct_era5.py`): it does not
   move Tp towards the delivered run, which led to 13b section 1b (the delivered forcing
   against ERA5 at its own points).

## The comparison with the delivered run, in words

- **Method (13a).** HyWaves on the delivered forcing reproduces the delivered run at 8 m,
  1985-2023, in Hs, Tp and direction: the differences below are the forcing, not the
  method. Its small positive Hs offset is in the small seas (oblique or offshore-pointing
  seas, where the delivered run sends almost nothing to 8 m; its flat days are part of it),
  not in storms (13d conclusions).
- **Forcing (13b, sections 1 and 1b).** The delivered boundary is daily means of an ERA5 product, not
  exactly ERA5 as Earth Data Hub serves it (Hs lower at the same points), and its "Tp" is a
  mean period (between Tm-1,0 and Tm01), not the peak: that is the whole Tp gap with
  HyWaves on `WHACS_cal`, which is close to the buoys' peak period where the delivered Tp
  is low. 16 distinct series for its 24 points. On about 4 % of the days (winter) the daily
  mean direction points offshore and the 8 m line goes almost flat in the delivered run.
  Hs of the two products agree on average over the 39 years, with opposite local biases
  in the southern and northern halves of the line (13b, along the coast).
- **Wind (13c, 2018).** Missing wind costs Hs in strong local wind (underestimate growing
  with speed, for the dynamic run without wind and for HyWaves alike); full ERA5 wind in
  SnapWave fixes the storms but overshoots in moderate wind. Wind stays out of the
  reconstruction (`hywaves/WIND.md`).
- **Summary (13d).** Every product on the same sites and days: the 39 years, 2018 at 8 m
  against the dynamic run, 2018 at the buoys near the line.

## How to check it

In this order (each step stands on the previous one): `python -m hywaves validate
NorthCarolina/` and the GUI (metamodel holdout, buoys, SWOT); 09b (sum vs dynamic, 2018);
10a, 10b; then 13a (method), 13b (the forcing first: the goal table and section 1b, then each
hindcast along the line and at the buoys), 13c (wind: the table by wind speed), 13d (summary).

## Runs

Chains of `tmp/`, logs in `logs/`: `run_chain_weekend.sh` (the 2026-12-05 chain);
`run_delivery.sh [notebooks]` (13a, 13b, 13d by default; 13a ~35 min, 13b ~2 h once the
`WHACS_cal` store holds 1985-2023, ~7 h from scratch on 48 cores; 13d ~1.5 h);
`run_wind.sh` (ERA5 wind 1979-2023 with the Earth Data Hub key of `~/.netrc` -> 08 wind on,
2018 -> 13c) and `run_wind_resume.sh` (resubmits the hours without output, `run_08.py resume
on`, postprocesses, 13c); `run_era5.sh` (07a_Offshore_ERA5); `reconstruct_era5.py [first
last]` (HyWaves on bulk ERA5 at the 8 m sites and the buoys, wl 0; 2018 done, 1985-2023 ~7 h).
13b section 1b reads Earth Data Hub the first time (`EDH_API_KEY`), then its kept file.

Still missing: spreading and spectra of the ten CDIP buoys (`bluemath_tk.waves.cdip`, as in
Samoa's notebook 03): notebook 11 needs them.

Known limits: bulk WHACS spreading is above SnapWave's 55° limit in part of the hours
(as in Samoa); the mesh datum is the unknown one of its DEM; buoy 41025 has been
moored at more than one position (the current one is used).

## Notebooks

Run from this folder, in order; `tmp/` holds them as scripts for the cluster
(`run_inputs.sh`, `run_chain_weekend.sh`).

| | Notebook | Does |
| --- | --- | --- |
| 01 | `01_Generate_tiff_from_GEBCO` | AoI from the mesh open boundary; raster GEBCO 2026 + mesh depths |
| 02 | `02_Create_mesh_by_bluemesh2d` | Checks the delivered mesh and its open boundary (nothing is meshed) |
| 03 | `03_Generate_Observations_Configuration` | NDBC buoys, their hourly records, the output sites |
| 04 | `04_Select_Goals_by_Hindcasts` | Goals along the open boundary and their sectors |
| 05 | `05_Metamodel_Cases_Generation` | Training cases |
| 06 | `06_Validate_Metamodel` | Fit and holdout check |
| 07a | `07a_Offshore_WHACS` | WHACS at the goals from the archive (`utils/whacs.py`) |
| 07a | `07a_Offshore_ERA5` | ERA5 waves at the goals |
| 07b | `07b_Satellite_Calibration` | IMOS calibration -> `WHACS_cal` |
| 07c | `07c_Water_Level_and_Wind` | CODEC water level at the goals, ERA5 wind |
| 08 | `08_Dynamic_Cases_Generation` | Hourly reference run of 2018 |
| 08b | `08b_Storm_Maps` | The largest 2018 storms: dynamic maps vs the reconstruction and the buoys |
| 09a | `09a_Breaking` | Breaking ceiling of the training cases: the check of the Tp-band cap |
| 09b | `09b_Validate_Linear_Summation` | Reconstruction vs the reference run |
| 10a | `10a_Validate_Buoys` | Everything vs the buoys |
| 10b | `10b_Validate_SWOT` | Reconstruction vs SWOT KaRIn on 2 km cells |
| 11 | `11_Validate_Spectra` | Spectra (waits for the CDIP spectra) |
| 12 | `12_Final_Plots` | Portal figures |
| 13a | `13a_Delivery_Same_Forcing` | HyWaves on the delivered ERA5 boundary vs the delivered daily run, 1985-2023 at 8 m: method and setup |
| 13b | `13b_Delivery_Hindcast` | HyWaves `WHACS_cal` (daily means) vs the delivered run: offshore forcing, what the delivered forcing is (ERA5 at its 24 points), 8 m line, method vs forcing split, buoys near the line, storms |
| 13c | `13c_Wind_Effect` | 2018 dynamic runs without and with ERA5 wind: what wind adds, against the buoys with the reconstruction, storms |
| 13d | `13d_Delivery_Summary` | Summary for the delivery: the 39 years at 8 m, 2018 at 8 m against the dynamic run, 2018 at the buoys with every product on the same days, storms, one table |

## JSON keys

`paths` (AoI, merged raster, mesh), `onshore_waves`, `offshore_waves` (`WHACS`,
`WHACS_cal`, `ERA5`, `ERA5_delivery` = the delivered boundary at the goals, 13a), `satellite` (IMOS), `swot` (SWOT KaRIn validation), `forcing` (ERA5 wind, CODEC water level),
`simulations` (SnapWave with `coast_depth`; `bounds` from WHACS at the goals; the
isobaths of `output_sites_config`), `metamodel` (sets `buoys`, `transects`, `isobaths`).
