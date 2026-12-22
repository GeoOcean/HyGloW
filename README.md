<p align="center">
  <img src="assets/logo.svg" alt="HyGloW — Hybrid Global Wave downscaling" width="100%">
</p>

> [!NOTE]
> HyGloW is part of the [BlueMath](https://github.com/GeoOcean/BlueMath)
> ecosystem and follows its philosophy: open-source, hybrid methods (a few
> physics runs + statistics), generic code in
> [bluemath_tk](https://github.com/GeoOcean/BlueMath_tk) and shared,
> reproducible use cases built on it.

HyGloW turns an offshore wave hindcast into nearshore waves for any coast:
a few hundred runs of a nearshore wave model (SnapWave or SWAN) train a
metamodel that reconstructs decades of hourly waves, bulk or full spectra.
Any offshore hindcast works (e.g. WHACS or ERA5, raw or calibrated against
satellite altimetry), with the water level of another one (e.g. CODEC); hourly
runs of the same model, with wind and water level, check the result.
How it works: [`hywaves/README.md`](hywaves/README.md).

## Install

A Python ≥ 3.11 environment with `bluemath_tk` (from its `develop` branch),
`bluemesh2d`, `wavespectra`, `xarray`, `geopandas`, `rioxarray`:

```bash
pip install "git+https://github.com/GeoOcean/BlueMath_tk.git@develop"
```

and the wave model, [SnapWave](https://github.com/danoroelvink/snapwave/) or
SWAN, on your PATH (or on a SLURM cluster), from notebook 05 on; the case JSON
loads it (`simulations.<model>.slurm.setup`).

**SnapWave build.** HyGloW needs each boundary point's spectrum centred on its
own direction: with SnapWave's one mean direction for the whole boundary, the
run forced by all goals is not the sum of the goal runs. Until that change is
merged upstream, build the branch `perpoint-boundary-direction` of
[tausiaj/SnapWave](https://github.com/tausiaj/SnapWave/tree/perpoint-boundary-direction)
(upstream `main` plus that one commit). On the GeoOcean cluster it is the module
`snapwave/b663c81-wind2` (the same results at `sector = 360`, the HyGloW
setting).

**Offshore data.** WHACS is read from a local copy of its global archive
(`archive` in the WHACS `offshore_waves` entry; one folder per variable with
the monthly netCDF files of the SMC grid, as CSIRO publishes them,
[doi:10.25919/shdk-7p29](https://doi.org/10.25919/shdk-7p29)). On the GeoOcean
cluster it is `/lustre/geocean/DATA/CSIRO/WHACS/global-smc`; elsewhere,
download the 20 variables 07a reads (`hs fp dir spr` and `phs ptp pdir pspr`
0-3, about 14 TB for 1979-2026) or ask GeoOcean for the goal series of your
case. ERA5 needs an Earth Data Hub key (`EDH_API_KEY`).

## Make your case

```bash
python -m hywaves start --name MyCase
```

1. Fill in `MyCase/MyCase.json` (replace the `TODO`s).
2. Run the notebooks in order; `MyCase/README.md` says what each one needs.
3. `python -m hywaves validate MyCase/` tells you what is missing at any time.

To see a finished case first: [Netherlands](Netherlands/) (Belgian and Dutch
coasts, 10 goals, 38 buoys, wind and water level). The results of every case
are in the GUI: `cd GUI && python app.py` (http://localhost:8050).

## Share your results

`python -m hywaves publish MyCase/` writes `MyCase/portal/`, the small bundle
the GUI reads; commit it and open a pull request, or keep the case in your
own repository and add it to `GUI/catalog/cases.yaml`.

## Repository

| Path | |
| --- | --- |
| `hywaves/` | The method, the case template and the command line |
| `Netherlands/`, `NewSouthWales/`, `Samoa/` | The paper cases |
| `Balearic/`, `DeltaEbro/`, `Okinawa/`, `NorthCarolina/` | More cases (each README says its state) |
| `GUI/` | Results explorer |
| `deck/` | Slides, published on GitHub Pages |

Generic code lives in [bluemath_tk](https://github.com/GeoOcean/BlueMath_tk);
examples in [BlueMath](https://github.com/GeoOcean/BlueMath).

Built by [GeoOcean](https://github.com/GeoOcean) (Universidad de Cantabria).
Contact: Javier Tausía ([@tausiaj](https://github.com/tausiaj),
[tausiaj@unican.es](mailto:tausiaj@unican.es)). Licensed under
[GPLv3](LICENSE).
