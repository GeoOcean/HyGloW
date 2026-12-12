# HyGloW Results Explorer

A Dash portal for the HyGloW cases. It reads only each case's `portal/`
(written by `python -m hywaves publish {Case}/`), never inputs or `outputs/`,
so a deployment needs the repository and the bundles alone.

```bash
cd GUI
pip install -r requirements.txt
python app.py            # http://localhost:8050
```

The landing page is a world map with every case's area; click one to open
its map and the drawer of tabs at the bottom: Metamodel Validation (09b,
linear sum vs dynamic run), Buoy Validation (10a, one panel per buoy type and
period), Goals Validation (06 holdout), Depth Cap (09a, the Hs/h ceiling per
boundary-Tp band and site group) and Final Plots (12); the header links the
report. The same world map draws and exports a new area of interest as a
shapefile for `inputs/AoI_Polygons/`. The case map also shows the SWOT
validation cells (notebook 10b) when the bundle has them, coloured by the bias
MM − SWOT. Earlier versions of a case (`portal_<tag>/`, from
`python -m hywaves snapshot`) appear in the case dropdown.

## Add a case

1. Run its notebooks 06, 09a, 09b, 10a, 10b and 12 (their save cells), then
   `python -m hywaves publish {Case}/` and commit `{Case}/portal/`.
2. Add it to `catalog/cases.yaml` (`case_dir`, `continent`, authors). The
   tabs show the MDA size the bundle's 09b and buoy exports were run at.
3. Restart the app (also after a re-publish: the world map is built once per
   process).

## Tests

```bash
cd GUI
python -m unittest discover -s tests -t .                  # every tab renders, every case and snapshot
tests/setup_browser.sh                                      # once: Playwright + Chromium in tests/.browser/
tests/.browser/venv/bin/python tests/browser_check.py      # click through it all (~20 min)
```

`browser_check.py` starts the app on port 8077 (or `--url` a running one),
`--shots` saves screenshots in `tests/shots/`; exit status 1 if anything was flagged.

## Deploy

```bash
cd GUI
HYGLOW_URL_BASE=/hyglow/ gunicorn app:server -b 127.0.0.1:8050
```

`HYGLOW_URL_BASE` only when served under a sub-path (the proxy forwards the
prefix unchanged, e.g. nginx `location /hyglow { proxy_pass
http://localhost:8050/hyglow; }`). Updating = publish locally, commit, pull
on the server, restart.

Reports (`portal/book/`, a Jupyter Book of the case README and notebooks
built by `publish`, needs `jupyter-book`) are git-ignored: copy them to the
server by hand, published with the same prefix (`publish --url-base
/hyglow/`).

The world reference layers in `catalog/` (coastline, 200 m isobath, coastal
buffer) are simplified from `QGIS/HyWorld/` by
`catalog/build_sandbox_layers.py` (needs shapely and geopandas).
