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
- **Buoys**: hourly Hs, Tp and mean direction from the ShoreShop NDBC tables
  (`utils/shoreshop_buoys.py`), no spreading. Ten of them are CDIP stations, whose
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

## Where it stands and what to do next

**Status (2026-12-05).** Migrated to hywaves 0.19 (template `utils/`, notebooks 07a, 07b, 08b,
09a, 09b, 10a, 10b, 11 from the template; 09 -> 09b, 10 -> 10a; `swot` block, WHACS `archive`).
The 14,770 training cases of 2026-11-16 are kept: same SnapWave module, template and setup as
now (one, goal case 2913, gave no output). Their first holdout sweep failed at MDA 800
(a near-singular GP covariance at prediction; fixed in bluemath_tk, `CHOLESKY_JITTER`).

Done and published (2026-12-05, `tmp/run_chain_weekend.sh`, logs `logs/chain*.log`; previous logs
`logs/chain_2026-11-16*.log`): 07a (WHACS 1979 to 2026-01 from the archive), 07b (per-goal
`WHACS_cal`), 05 postprocess again (`dw`), 06, 08 (2018, hourly), the 2018 reconstruction (every
set, bulk and spectral), 08b, 09a, 09b, 10a (1988-11 to 2018 with CODEC, and 2019 to 2026-01 with
`wl=0`, notebook in `logs/`), 10b, 12. The per-goal `WHACS_cal` exceeds the training bounds in a
handful of hours (the bounds check in `logs/chain.log`: the Hs bound only at Isabel's peak, goal 5),
which the metamodel extrapolates.

Next: compare the `transects` set with the delivered daily run
(`inputs/delivery_2026-11-15/snapwave_NC_his.nc`, ERA5-forced, no wind, no water level); 11
when the CDIP spectra are in.

Still missing, not needed for the run above:

- ERA5 waves (`07a_Offshore_ERA5`) and the wind of 07c: set `EDH_API_KEY` first. Wind
  is only a forcing of the dynamic runs; the reconstruction has none
  (`hywaves/WIND.md`).
- Spreading and spectra of the ten CDIP buoys (`bluemath_tk.waves.cdip`, as in Samoa's
  notebook 03): notebook 11 needs them.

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

## JSON keys

`paths` (AoI, merged raster, mesh), `onshore_waves`, `offshore_waves` (`WHACS`,
`WHACS_cal`, `ERA5`), `satellite` (IMOS), `swot` (SWOT KaRIn validation), `forcing` (ERA5 wind, CODEC water level),
`simulations` (SnapWave with `coast_depth`; `bounds` from WHACS at the goals; the
isobaths of `output_sites_config`), `metamodel` (sets `buoys`, `transects`, `isobaths`).
