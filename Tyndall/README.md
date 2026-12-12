# Tyndall

Planned case (not started): nearshore waves around Tyndall Air Force Base, Florida
Panhandle (Gulf of Mexico), hit by Hurricane Michael on 10 October 2018. This folder holds
only this note and `tmp/whacs_check/` (git-ignored) until the case is started (section
"If we build the case").

## Do we need HyWaves here? (2026-12-10)

Raw WHACS (0.0625°, ~6.5 km; 280 nodes in the box -86.4 to -85.0, 29.3 to 30.4, 58 of them
shallower than 20 m) was checked against everything available (`tmp/whacs_check/`:
`extract_whacs.py`, `fetch_sat.py`, `analyse.py`, `buoys_metrics.csv` and the downloaded
records):

- **Deep buoys** (42039, 42036, 42012, 1983-2023): good correlation, a small low bias, Tp
  slightly short; storm peaks 10-20 % low, up to ~35 % (Michael at 42039: 9.4 m buoy, 7.7 m
  WHACS).
- **IMOS passes** at the nodes (depth >= 10 m, 2019-2025) agree as well down to the <20 m
  nodes.
- **SWOT KaRIn** (2023-2025, nadir-screened) reads higher than WHACS, mostly KaRIn's own high
  reading below 1 m (the conventional altimeters on the same passes do not show it); storm
  passes agree. Nothing within 2 km of the coast.
- **Scripps NOPP drifters** (Helene, 2024-09-24 to 10-06, 31-130 m): the only open-water
  check inside the box; good overall, the Helene peak low (5.0 m drifter, 3.8 m WHACS).

**Conclusion.** Calibrated WHACS (07b) is probably enough for the open coast at ~10-20 m: the
low storm peaks are a calibration matter, not a HyWaves one. HyWaves is needed only for
5 m, the surf zone, the bays and behind the barrier islands, and there no measurement can
check it except the Mexico Beach pier gauge during Michael and the dynamic run.

## What was found (2026-11-16; buoys and web search 2026-12-10)

**Domain.** The shelf edge is close and steep off Panama City and Tyndall: the 50, 100
and 200 m isobaths are all 31-47 km from the coast (GEBCO 2026, nearest distance), so an
offshore boundary ~50 km out and one on the 200 m isobath are the same thing there. East
of Cape San Blas the shelf widens (200 m is 113 km off St George Island; at 50 km due
south of Mexico Beach it is only ~17 m deep). Proposal: offshore boundary on the ~200 m
isobath from Panama City Beach (or Destin) to Cape San Blas, closing at Cape San Blas.

**Bathymetry** (NOAA NCEI THREDDS, `https://www.ngdc.noaa.gov/thredds/dodsC/regional/`):

| File | Resolution | Extent | Datum |
| --- | --- | --- | --- |
| `panama_city_13_mhw_2010.nc` | 1/3" | -86.10 to -85.20, 29.55 to 30.50 (all of Tyndall) | MHW |
| `destin_13_navd88_2016.nc` | 1/3" | -86.80 to -86.07, 30.00 to 30.53 | NAVD88 |
| `northern_gulf_1_mhw_2010.nc` | 1" | -90.75 to -85.00, 28.50 to 31.25 (past the shelf edge) | MHW |
| `apalachicola_bay_g100_30m.nc` | 30 m (UTM) | Apalachicola Bay | - |

Offsets to MSL from the Panama City gauge (NOS 8729108, epoch 1983-2001): MHW is 0.19 m
above MSL (`offset = +0.19` for the MHW DEMs), NAVD88 is 0.03 m below MSL. Microtidal
(mean range ~0.4 m). The 2010 DEM predates Michael (Crooked Island and Shell Island
changed in 2018).

**Offshore hindcasts** (`QGIS/HyWorld/hindcasts/`): WHACS nodes every ~6.5 km, ERA5 waves
every 0.5°, CODEC stations every 7-22 km: enough for goals ~40 km out. CODEC ends in
2018 and includes Michael.

**Wave observations.** No wave buoy with a record lies inside the domain. Searched: the local
NDBC (`/lustre/geocean/DATA/NOAA/NDBC/processed/nc/`) and GLOBES archives, NDBC's station
table and historical files (42005 1978-80, 42027/42028 2025, csbf1, sgof1: wave columns
empty), and the ERDDAPs of USGS, GCOOS, SECOORA, IOOS, NCEI, CDIP and Scripps LDL by
bounding box. What exists:

| Source | Where / when | Use |
| --- | --- | --- |
| NDBC 42039 / 42036 / 42012 | Deep, 85-150 km outside the domain, 1983-2023 | Checks of the offshore hindcast only (`tmp/whacs_check/`) |
| USGS rapid gauge FLBAY03283 (Flood Event Viewer `MichaelOct2018`) | Mexico Beach pier, Michael; Hs from pressure (~2 m in the surf zone) | The one nearshore check, inside the dynamic year; the STN API refuses scripts: download by hand |
| USGS Spotter (Reefense, ERDDAP `Waves_tafb_nc` at `cmgds.marine.usgs.gov`) | 30.025 N 85.477 W, ~6 m, Jan-Jun 2025 | Sheltered: in the sound behind the Tyndall barrier (NOAA 1/3" DEM: land 30.02-29.97 N due south; Hs ~0.1 m median, <0.5 m all season). Only if the mesh covers the sound, and wind matters there |
| Scripps NOPP drifters (`erddap.ldl.ucsd.edu`, `NOPP_Storm_Sensor`) | 2 drifters across the shelf (31-130 m), Helene 2024 | Moving: not a 10a buoy; a case-script check of the offshore source |
| CDIP 129 (`erddap.cdip.ucsd.edu`, `wave_agg`) | Fort Walton Beach, Sep-Nov 2004 (misses Ivan) | Outside, west of Destin |
| WAVCIS ADCP off Eglin AFB (Stone and Luo 2009) | ~11 m, 2005-2008 | Outside; data not found online |
| TREX13 quadpods (Navy, J. Oper. Oceanogr. 2022) | Off Panama City, spring 2013 | One month; ask the authors |
| Navy Stage I/II towers (pressure arrays, 32 m and 19 m) | Off Panama City Beach, 1970s | Before WHACS; paper reports only |
| Reefense pressure gauges (Rutgers, PNAS) | Fore/back reef at Tyndall, 2024-2025 | Sheltered reef; ask the authors |
| Panama City Beach AWAC/Aquadopp (sand borrow study, ~2010) | 23 m and nearshore | Short consultancy deployment; not public |

Other stations in the box are tide gauges (NOS 8729108 Panama City, 8729210 Panama City Beach,
8728690 Apalachicola, the St Andrew Bay network), a Hohonu water-level sensor at Mexico Beach
and met stations (sgof1, KPAM).

## If we build the case

Only if question 1 asks for the shallow coast or the bays (see the conclusion above).

1. **Start.** Move this README aside, `python -m hywaves start --name Tyndall` (refuses an
   existing folder), put it back, and keep `tmp/whacs_check/`.
2. **JSON** (`Tyndall.json`): `name`, `description`; `offshore_waves` WHACS (archive) and
   `WHACS_cal` after 07b; `forcing.water_level` CODEC, `forcing.wind` ERA5; model
   `snapwave` (module `snapwave/b663c81-wind2`). Training bounds from WHACS at the goals
   after 07a/07b, not before: Hs at least the calibrated Michael peak at the goals (~8-10 m),
   Tp from the hindcast at the goals (short Gulf seas: lower bound ~2.5 s, as NewSouthWales), `max_steepness` from the
   calibrated storms (NorthCarolina needed 0.07), `wl` to cover Michael's surge (~4-5 m at
   Mexico Beach; CODEC is probably low, so set it from the USGS high-water marks, not from
   CODEC), and the lower end ~-0.5 m (microtidal).
3. **01 topobathy.** GEBCO 2026 merged with the NOAA DEMs above (`bluemath_tk.topo_bathy.merge`,
   as in Samoa): `panama_city_13` (+0.19 m to MSL), `northern_gulf_1` (+0.19 m) offshore,
   `destin_13` (-0.03 m) if the domain goes west of -86.1.
4. **02 mesh.** Open boundary on the ~200 m isobath, closed at the coast at both ends
   (`simulations.snapwave.coast_depth` if the mesh is built elsewhere). Decide whether St
   Andrew Bay / the sound behind Crooked Island are in (question 3): inside, the waves are
   local wind sea, which the reconstruction leaves out.
5. **03 observations and output sites.** No buoy inside the mesh except the Mexico Beach pier
   gauge (`instrument_id` e.g. `FLBAY03283`, `measured_depth` from the USGS sheet; Hs only,
   like the Samoa ADCPs; processed hourly record in `inputs/Observations/processed/`),
   and the Spotter only if the sound is meshed. Check that Hs in the USGS file is a wave
   height (4σ of the surface from pressure, corrected for depth attenuation) before using
   it. Isobaths 5, 10, 20, 50 m as the template; the 10-20 m ones are where WHACS can
   be compared directly.
6. **04 goals.** On the ~200 m boundary, on WHACS nodes (~6.5 km apart: a goal every 2-3
   nodes); Gulf waves come from the south, so the sectors open to ~90-270°.
7. **05/06** as any case (SLURM arrays; the user launches them).
8. **07a** WHACS 1979 to 2026-01; **07b** calibration: section 5 (deep buoys) finds no buoy in
   the mesh, so judge the calibration on SWOT (section 6) and by re-running
   `tmp/whacs_check/analyse.py` with `WHACS_cal` at the goals against 42039, 42036, 42012 and
   the drifters; watch the storm peaks (the raw ones are low). **07c** CODEC 2018 + ERA5 wind.
9. **08 dynamic year 2018** (Michael), wind on and off: with no nearshore buoy, the dynamic run
   is the main referee; the wind-on run says how much the missing wind costs at Michael's
   landfall (`hywaves/WIND.md`).
10. **09a/09b** as any case. **10a** only the pier gauge (Michael) and, if meshed, the Spotter
   (2025, `wl=0`). **10b** SWOT is the main nearshore check (not within 2 km of the coast).
   **11** no spectra (skip). **12**, publish.

## Questions (user)

1. **Coastline extent and depth**: only Tyndall's shore (Shell Island to Mexico Beach,
   ~30 km), or Panama City Beach to Cape San Blas? And which depths: if 10-20 m on the open
   coast is enough, calibrated WHACS may do without a case.
2. **Mesh**: bluemesh2d (notebook 02), or the DistMesh scripts that built the North
   Carolina mesh (`NorthCarolina/inputs/delivery_2026-11-15/nc_mesh/`, DEM straight to a
   SnapWave mesh with the open boundary and output points)?
3. **Bays and the sound** (St Andrew Bay, behind Crooked Island): in the mesh or not? Inside,
   waves are local wind sea, outside what the reconstruction does.
4. **Caveats to accept**: the Gulf is fetch-limited and Michael was wind-driven, so the
   missing wind in the reconstruction (`hywaves/WIND.md`) will be the largest error here;
   CODEC (GTSM) probably underestimates Michael's surge (about 4 m at Mexico Beach), which
   also sets `bounds.wl`.
