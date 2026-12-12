"""Unit tests for ``hywaves.publish`` (the ``publish`` command) and the
``portal.*`` staleness checks it enables in ``validate``."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from hywaves.cli import main
from hywaves.validate import WARN, validate_case
from hywaves.publish import PublishError, publish_case


METRICS_HEADER = "goal,metamodel,mda_candidate,group,variable,n,bias,rmse,r2"


def _quiet(_msg: str) -> None:
    pass


class _CaseFixture(unittest.TestCase):
    """A minimal portal-ready case: config, goals, observations, one metrics file."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        # no jupyter-book unless a test adds the fake one (the real build is slow)
        path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(["/usr/bin", "/bin"])
        self.addCleanup(os.environ.__setitem__, "PATH", path)
        self.case_dir = Path(self._tmp.name) / "PubCase"
        self.case_dir.mkdir()
        self.config = {
            "name": "PubCase",
            "description": "A minimal publishable case.",
            "paths": {},
            "onshore_waves": "inputs/Observations/obs.json",
            "offshore_waves": [],
            "simulations": {"goals_file": "inputs/Goals/Goals.json"},
        }
        self._write_json(
            "inputs/Goals/Goals.json",
            {"goals": {"1": {"target": {"longitude": 1.0, "latitude": 2.0}, "angles": [10, 20]}}},
        )
        self._write_json(
            "inputs/Observations/obs.json",
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [1.1, 2.1]},
                        "properties": {"instrument_id": "B1", "name": "Buoy 1"},
                    }
                ],
            },
        )
        self._write_metrics("goal_01", ["1,isobaths,50,10m,hs,100,0.01,0.1,0.9"])
        self._write_config()

    def _write_json(self, rel: str, data) -> Path:
        path = self.case_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    def _write_config(self) -> None:
        self._write_json("PubCase.json", self.config)

    def _write_metrics(self, goal_dir: str, rows: list[str], header: str = METRICS_HEADER) -> Path:
        path = self.case_dir / "outputs" / goal_dir / "isobaths" / "validation_metrics.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join([header, *rows]) + "\n")
        return path

    def _publish(self, **kwargs):
        return publish_case(self.case_dir, log=_quiet, **kwargs)

    @property
    def portal(self) -> Path:
        return self.case_dir / "portal"

    def _manifest(self) -> dict:
        return json.loads((self.portal / "manifest.json").read_text())


class TestPublishBasics(_CaseFixture):
    def test_unpublishable_case_raises_and_writes_nothing(self) -> None:
        self.config["description"] = ""
        self._write_config()
        with self.assertRaises(PublishError) as ctx:
            self._publish()
        self.assertIn("config.description", str(ctx.exception))
        self.assertFalse(self.portal.exists())
        self.assertFalse((self.case_dir / "portal.tmp").exists())

    def test_minimal_case_bundle_layout(self) -> None:
        result = self._publish()
        for name in ("case.json", "goals.json", "observations.json", "validation_metrics.csv", "manifest.json"):
            self.assertTrue((self.portal / name).is_file(), name)
        self.assertEqual(json.loads((self.portal / "case.json").read_text())["name"], "PubCase")
        # Optional layers with nothing to build are skipped with a reason, not fatal.
        for layer in ("aoi", "isobaths", "output_sites", "gui_figures", "book"):
            self.assertIn(layer, result.skipped)
        self.assertFalse((self.case_dir / "portal.tmp").exists())
        self.assertFalse((self.case_dir / "portal.old").exists())

    def test_manifest_records_files_sources_and_skips(self) -> None:
        result = self._publish()
        manifest = self._manifest()
        self.assertEqual(manifest["case"], "PubCase")
        self.assertEqual(set(manifest["files"]), set(result.files))
        self.assertNotIn("manifest.json", manifest["files"])
        self.assertIn("PubCase.json", manifest["sources"])
        self.assertIn("outputs/goal_01/isobaths/validation_metrics.csv", manifest["sources"])
        self.assertIn("outputs/goal_*/*/validation_metrics.csv", manifest["source_patterns"])
        self.assertEqual(manifest["skipped"], result.skipped)
        self.assertIn("commit", manifest["bluemath_tk"])
        case_manifest = json.loads((self.case_dir / ".hywaves" / "manifest.json").read_text())
        self.assertEqual(case_manifest["bluemath_tk"], manifest["bluemath_tk"])

    def test_metrics_are_merged_with_union_of_columns(self) -> None:
        self._write_metrics(
            "goal_02",
            ["2,isobaths,50,10m,hs,100,0.02,0.2,0.8,isobath"],
            header=METRICS_HEADER + ",site_source",
        )
        self._publish()
        lines = (self.portal / "validation_metrics.csv").read_text().splitlines()
        self.assertEqual(lines[0], METRICS_HEADER + ",site_source")
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[1].startswith("1,") and lines[1].endswith(","))
        self.assertTrue(lines[2].endswith(",isobath"))

    def test_republish_replaces_the_whole_bundle(self) -> None:
        self._publish()
        (self.portal / "leftover.txt").write_text("stale")
        self._publish()
        self.assertFalse((self.portal / "leftover.txt").exists())

    def test_optional_csv_outputs_are_copied(self) -> None:
        mm = self.case_dir / "outputs" / "metamodel_validation" / "period_2020.csv"
        mm.parent.mkdir(parents=True)
        mm.write_text("a\n1\n")
        buoy = self.case_dir / "outputs" / "buoy_validation" / "offshore_summary_2020.csv"
        buoy.parent.mkdir(parents=True)
        buoy.write_text("a\n1\n")
        ceilings = self.case_dir / "outputs" / "breaking" / "band_ceiling_summary.csv"
        ceilings.parent.mkdir(parents=True)
        ceilings.write_text("source,group,tp_min,tp_max,n_sites,mean,p10,median,p90\n")
        (ceilings.parent / "band_ceiling.csv").write_text("site\n")
        self._publish()
        self.assertTrue((self.portal / "depth_cap" / "band_ceiling_summary.csv").is_file())
        self.assertFalse((self.portal / "depth_cap" / "band_ceiling.csv").exists())
        self.assertTrue((self.portal / "metamodel_validation" / "period_2020.csv").is_file())
        self.assertTrue((self.portal / "buoy_validation" / "offshore_summary_2020.csv").is_file())

    def test_swot_validation_without_pairs(self) -> None:
        out = self.case_dir / "outputs" / "swot_validation"
        (out / "isobaths").mkdir(parents=True)
        for rel in ("cells.geojson", "cells.csv", "settings.json", "isobaths/metrics_groups.csv",
                    "isobaths/metrics_cells.csv", "isobaths/pairs.csv"):
            (out / rel).write_text("x\n")
        result = self._publish()
        swot = self.portal / "swot_validation"
        self.assertTrue((swot / "cells.geojson").is_file())
        self.assertTrue((swot / "isobaths" / "metrics_groups.csv").is_file())
        self.assertFalse((swot / "isobaths" / "pairs.csv").exists())
        self.assertNotIn("swot_validation", result.skipped)

    def _fake_jupyter_book(self) -> None:
        """A `jupyter-book` on PATH that writes a site with BASE_URL and a theme bundle."""
        bin_dir = Path(self._tmp.name) / "bin"
        bin_dir.mkdir(exist_ok=True)
        exe = bin_dir / "jupyter-book"
        exe.write_text(
            "#!/bin/sh\n"
            "mkdir -p _build/html _build/templates/site/myst/book-theme/public/build\n"
            'echo "<a href=\\"$BASE_URL/x\\">x</a>" > _build/html/index.html\n'
            "echo js > _build/templates/site/myst/book-theme/public/build/app.js\n"
        )
        exe.chmod(0o755)
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"

    def test_book_is_built_from_the_notebooks_not_checksummed_and_skippable(self) -> None:
        self._fake_jupyter_book()
        for name in ("01_First.ipynb", "05b_Extra.ipynb", "10_Last.ipynb", "scratch.ipynb"):
            (self.case_dir / name).write_text("{}")

        result = self._publish(url_base="/hyglow/")
        self.assertTrue(result.book)
        self.assertEqual(result.book_url, "/hyglow/case-book/pubcase")
        self.assertIn('href="/hyglow/case-book/pubcase/x"', (self.portal / "book" / "index.html").read_text())
        self.assertTrue((self.portal / "book" / "myst_assets_folder" / "app.js").is_file())
        self.assertFalse(any(k.startswith("book/") for k in self._manifest()["files"]))
        self.assertEqual(self._manifest()["book_url"], "/hyglow/case-book/pubcase")
        # built in tmp/book/, from the numbered notebooks in order; no book/ in the case
        toc = (self.case_dir / "tmp" / "book" / "myst.yml").read_text()
        order = [toc.index(n) for n in ("01_First", "05b_Extra", "10_Last")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("scratch.ipynb", toc)
        self.assertFalse((self.case_dir / "book").exists())

        result = self._publish(book=False)
        self.assertFalse(result.book)
        self.assertFalse((self.portal / "book").exists())

    def test_book_skipped_without_jupyter_book(self) -> None:
        result = self._publish()
        self.assertFalse(result.book)
        self.assertIn("jupyter-book is not installed", result.skipped["book"])


class TestPublishImages(_CaseFixture):
    def _png(self, rel: str, size: tuple[int, int]) -> None:
        from PIL import Image

        path = self.case_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, "white").save(path)

    def test_large_figures_are_downscaled_small_ones_copied(self) -> None:
        from PIL import Image

        self._png("outputs/gui_figures/fig01_domain.png", (3000, 1500))
        self._png("outputs/buoy_validation/figures/buoy_B1.png", (800, 400))
        self._publish(max_image_px=1200)
        with Image.open(self.portal / "gui_figures" / "fig01_domain.png") as img:
            self.assertEqual(img.size, (1200, 600))
        small = self.portal / "buoy_validation" / "figures" / "buoy_B1.png"
        src = self.case_dir / "outputs" / "buoy_validation" / "figures" / "buoy_B1.png"
        self.assertEqual(small.read_bytes(), src.read_bytes())


class TestPublishAoi(_CaseFixture):
    def test_shapefile_becomes_geojson(self) -> None:
        import shapefile

        shp = self.case_dir / "inputs" / "AoI_Polygons" / "PubCase_AoI.shp"
        shp.parent.mkdir(parents=True)
        with shapefile.Writer(str(shp), shapeType=shapefile.POLYGON) as w:
            w.field("name", "C")
            w.poly([[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]])
            w.record("aoi")
        self.config["paths"] = {"aoi_file": "inputs/AoI_Polygons/PubCase_AoI.shp"}
        self._write_config()

        result = self._publish()
        self.assertNotIn("aoi", result.skipped)
        data = json.loads((self.portal / "aoi.geojson").read_text())
        self.assertEqual(data["type"], "FeatureCollection")
        geometry = data["features"][0]["geometry"]
        self.assertEqual(geometry["type"], "Polygon")
        self.assertEqual(len(geometry["coordinates"][0]), 5)
        self.assertIn("inputs/AoI_Polygons/PubCase_AoI.dbf", self._manifest()["sources"])


#: A two-triangle ADCIRC grid covering [-0.1, 1.1]² (the raster of the isobath test).
SQUARE_GRID = """square
2 4
1 -0.1 -0.1 10.0
2 1.1 -0.1 10.0
3 1.1 1.1 10.0
4 -0.1 1.1 10.0
1 3 1 2 3
2 3 1 3 4
0 = open boundaries
0 = open boundary nodes
0 = land boundaries
0 = land boundary nodes
"""

SITES_CSV = """# grid: inputs/GRID/mesh.grd
lon,lat,source,source_id,source_label,nominal_depth,name,mesh_depth,status
1.0,4.0,isobath,10m_0,10m,10.0,,9.8,ok
2.0,5.0,mesh,Bay_7,Bay,6.0,,6.0,ok
2.5,5.5,isobath,10m_1,10m,10.0,,,outside_mesh
3.0,6.0,buoy,buoy_B1,waves,12.0,B1,11.0,ok
"""


class TestPublishMapLayers(_CaseFixture):
    def setUp(self) -> None:
        super().setUp()
        grid = self.case_dir / "inputs" / "GRID" / "mesh.grd"
        grid.parent.mkdir(parents=True)
        grid.write_text(SQUARE_GRID)
        self.config["simulations"].update(
            model="snapwave", snapwave={"grid_file": "inputs/GRID/mesh.grd"}
        )

    def test_isobaths_are_contoured_from_the_raster_inside_the_mesh(self) -> None:
        import numpy as np
        import rioxarray  # noqa: F401 — registers the .rio accessor
        import xarray as xr

        # Depth deepens linearly eastward: -0 m at x=0 → -40 m at x=1.
        x = np.linspace(0, 1, 41)
        y = np.linspace(0, 1, 11)
        z = np.tile(-40 * x, (y.size, 1))
        da = xr.DataArray(z[None], dims=("band", "y", "x"), coords={"band": [1], "y": y, "x": x})
        tif = self.case_dir / "inputs" / "GEBCO" / "topo.tiff"
        tif.parent.mkdir(parents=True)
        da.rio.write_crs("EPSG:4326").rio.to_raster(tif)

        self.config["paths"] = {"topobathy_file": "inputs/GEBCO/topo.tiff"}
        self.config["simulations"]["output_sites_config"] = {
            "isobaths": [{"name": "10m", "level": -10}, {"name": "20m", "level": -20}]
        }
        self._write_config()

        result = self._publish()
        self.assertNotIn("isobaths", result.skipped)
        isobaths = json.loads((self.portal / "isobaths.json").read_text())
        self.assertEqual([i["name"] for i in isobaths], ["10m", "20m"])
        # The -10 m contour sits at x=0.25 along the whole domain.
        xs = [pt[0] for seg in isobaths[0]["segments"] for pt in seg]
        self.assertTrue(xs and all(abs(v - 0.25) < 1e-6 for v in xs))
        self.assertIn("inputs/GRID/mesh.grd", self._manifest()["sources"])

    def test_output_sites_are_the_ok_sites_of_the_table_without_buoys(self) -> None:
        (self.case_dir / "outputs" / "output_sites_snapwave.csv").write_text(SITES_CSV)
        self._write_config()

        self._publish()
        sites = json.loads((self.portal / "output_sites.json").read_text())
        self.assertEqual(sites["source"], ["isobath", "mesh"])
        self.assertEqual(sites["label"], ["10m", "Bay"])
        self.assertEqual(sites["lon"], [1.0, 2.0])
        self.assertIn("outputs/output_sites_snapwave.csv", self._manifest()["sources"])

    def test_missing_source_is_skipped_not_fatal(self) -> None:
        self._write_config()
        result = self._publish()
        self.assertIn("output_sites_snapwave.csv not found", result.skipped["output_sites"])
        self.assertIn("isobaths declared", result.skipped["isobaths"])


class TestPortalStaleness(_CaseFixture):
    def _portal_findings(self):
        return [f for f in validate_case(self.case_dir) if f.code.startswith("portal.")]

    def test_unpublished_case_is_info_only(self) -> None:
        findings = self._portal_findings()
        self.assertEqual([f.code for f in findings], ["portal.missing"])

    def test_fresh_bundle_is_up_to_date(self) -> None:
        self._publish()
        self.assertEqual([f.code for f in self._portal_findings()], ["portal.ok"])

    def test_touched_but_unchanged_source_is_not_stale(self) -> None:
        self._publish()
        goals = self.case_dir / "inputs" / "Goals" / "Goals.json"
        stat = goals.stat()
        os.utime(goals, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        self.assertEqual([f.code for f in self._portal_findings()], ["portal.ok"])

    def test_edited_source_makes_bundle_stale(self) -> None:
        self._publish()
        self._write_json(
            "inputs/Goals/Goals.json",
            {"goals": {"1": {"target": {"longitude": 9.0, "latitude": 2.0}, "angles": [10, 20]}}},
        )
        findings = self._portal_findings()
        self.assertEqual([f.code for f in findings], ["portal.stale"])
        self.assertEqual(findings[0].severity, WARN)
        self.assertIn("Goals.json", findings[0].message)

    def test_new_output_file_makes_bundle_stale(self) -> None:
        self._publish()
        self._write_metrics("goal_02", ["2,isobaths,50,10m,hs,100,0.02,0.2,0.8"])
        findings = self._portal_findings()
        self.assertEqual([f.code for f in findings], ["portal.stale"])
        self.assertIn("goal_02", findings[0].message)

    def test_removed_source_makes_bundle_stale(self) -> None:
        self._publish()
        (self.case_dir / "outputs" / "goal_01" / "isobaths" / "validation_metrics.csv").unlink()
        codes = [f.code for f in self._portal_findings()]
        self.assertIn("portal.stale", codes)


class TestCliPublish(_CaseFixture):
    def _run(self, argv: list[str]) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_publish_exits_zero_and_reports_bundle(self) -> None:
        code, out = self._run(["publish", str(self.case_dir), "--no-book"])
        self.assertEqual(code, 0)
        self.assertIn("Portal bundle written", out)
        self.assertTrue((self.portal / "manifest.json").is_file())

    def test_publish_of_unready_case_exits_nonzero(self) -> None:
        self.config["description"] = ""
        self._write_config()
        code, out = self._run(["publish", str(self.case_dir)])
        self.assertNotEqual(code, 0)
        self.assertIn("not portal-ready", out)


if __name__ == "__main__":
    unittest.main()
