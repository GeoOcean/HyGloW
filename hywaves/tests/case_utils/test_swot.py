"""Case layer of the SWOT validation (utils.swot), on synthetic data."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd
import xarray as xr
from bluemath_tk.waves.altimetry import SquareGrid

from utils import swot as sw

GRID = SquareGrid.around([3.0, 3.2], [52.0, 52.2], size_km=2)


def _nodes() -> pd.DataFrame:
    """Set ``isobaths``: two nodes in cell 0_0, one in 5_5; set ``buoys``: one in 0_0."""
    rows = [("isobaths", "a", "isobath", "10m", 0, 0), ("isobaths", "b", "isobath", "10m", 0, 0),
            ("isobaths", "c", "isobath", "20m", 5, 5), ("buoys", "buoy_x", "buoy", "waves", 0, 0)]
    df = pd.DataFrame(rows, columns=["set", "site", "source", "label", "i", "j"])
    df["lon"], df["lat"] = GRID.centre(df["i"].to_numpy(), df["j"].to_numpy())
    return df.assign(depth=10.0, cell=[f"{i}_{j}" for i, j in zip(df["i"], df["j"])])


def _cells() -> pd.DataFrame:
    lon, lat = GRID.centre(np.array([0, 5]), np.array([0, 5]))
    return pd.DataFrame({"cell": ["0_0", "5_5"], "i": [0, 5], "j": [0, 5], "lon": lon, "lat": lat,
                         "group": ["10m", "20m"], "labels": ["10m;waves", "20m"], "depth_min": 10.0,
                         "depth_max": 10.0, "n_isobaths": [2, 1], "n_buoys": [1, 0], "goal": ["1", "2"]})


T0 = pd.Timestamp("2024-01-01")


def _swot() -> pd.DataFrame:
    """Cell 0_0: three passes (one screened); cell 5_5: one pass at 10:30."""
    times = [T0 + pd.Timedelta("10h30min"), T0 + pd.Timedelta("1D2h"), T0 + pd.Timedelta("2D"),
             T0 + pd.Timedelta("10h30min")]
    return pd.DataFrame({"cell": ["0_0", "0_0", "0_0", "5_5"], "i": [0, 0, 0, 5], "j": [0, 0, 0, 5],
                         "cycle": [1, 1, 2, 1], "pass": [7, 9, 7, 7], "time": times,
                         "hs": [2.0, 3.0, 9.0, 1.0], "hs_std": np.nan, "n": 1,
                         "nadir_hs": [2.0, 3.0, 2.0, 1.0], "ok": [True, True, False, True]})


def _reconstruct(time, n, *, metamodel, sites, **kwargs) -> xr.Dataset:
    """Hourly Hs: site a = hour index, b = 2 x hour index, c = 1, buoy_x = 5."""
    t = pd.date_range(T0, periods=72, freq="h")
    base = {"a": np.arange(72.0), "b": 2 * np.arange(72.0), "c": np.ones(72), "buoy_x": np.full(72, 5.0)}
    hs = np.stack([base[s] for s in sites], axis=1)
    return xr.Dataset({"hs": (("time", "sites"), hs)}, coords={"time": t, "sites": list(sites)})


def _offshore(name: str) -> xr.Dataset:
    t = pd.date_range(T0, periods=72, freq="h")
    return xr.Dataset({"hs": (("time", "goal"), np.stack([np.full(72, 4.0), np.full(72, 6.0)], axis=1))},
                      coords={"time": t, "goal": [1, 2]})


class TestSwotConfig(unittest.TestCase):
    def test_nadir_block_merged(self) -> None:
        with mock.patch.dict(sw.SWOT, {"cell_km": 3, "nadir": {"tol_m": 1.0}}, clear=True):
            cfg = sw.config()
        self.assertEqual(cfg["cell_km"], 3)
        self.assertEqual(cfg["nadir"]["tol_m"], 1.0)
        self.assertEqual(cfg["nadir"]["radius_km"], sw.DEFAULTS["nadir"]["radius_km"])

    def test_at_times(self) -> None:
        """Linear in time; NaN outside the series and across gaps longer than 1 h."""
        t = pd.DatetimeIndex(["2024-01-01T00", "2024-01-01T01", "2024-01-01T05"])
        series = xr.DataArray(np.array([[0.0, 10.0], [1.0, 20.0], [5.0, 60.0]]), dims=("time", "k"),
                              coords={"time": t})
        times = pd.DatetimeIndex(["2024-01-01T00:30", "2024-01-01T00:30", "2024-01-01T03", "2024-01-02"])
        out = sw._at_times(series, np.array([0, 1, 0, 0]), times.to_numpy())
        np.testing.assert_allclose(out[:2], [0.5, 15.0])
        self.assertTrue(np.isnan(out[2:]).all())


class TestCellPairs(unittest.TestCase):
    def setUp(self) -> None:
        patches = [
            mock.patch.object(sw, "cell_nodes", return_value=(_nodes(), GRID)),
            mock.patch.object(sw, "cells", return_value=_cells()),
            mock.patch.object(sw, "swot_cells", return_value=_swot()),
            mock.patch.object(sw.mm, "reconstruct", side_effect=_reconstruct),
            mock.patch.object(sw, "open_offshore_waves", side_effect=_offshore),
            mock.patch.dict(sw.SWOT, {"offshore": ["W"], "min_passes": 2, "max_screened": 0.5}, clear=True),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_cell_values_and_baseline(self) -> None:
        """Cell value = median of its nodes at the pass time; screened passes out."""
        pairs = sw.cell_pairs("isobaths", 100, resources=None)
        self.assertEqual(len(pairs), 3)  # the screened pass of 0_0 is out
        first = pairs[(pairs["cell"] == "0_0") & (pairs["cycle"] == 1) & (pairs["pass"] == 7)].iloc[0]
        self.assertAlmostEqual(first["mm_W"], np.median([10.5, 21.0]))
        self.assertEqual(first["n_nodes"], 2)
        self.assertAlmostEqual(first["off_W"], 4.0)  # goal 1
        other = pairs[pairs["cell"] == "5_5"].iloc[0]
        self.assertAlmostEqual(other["mm_W"], 1.0)
        self.assertAlmostEqual(other["off_W"], 6.0)  # goal 2
        self.assertEqual(sw.estimate_columns(pairs), ["mm_W", "off_W"])

    def test_mean_statistic(self) -> None:
        with mock.patch.dict(sw.SWOT, {"offshore": ["W"], "node_statistic": "mean", "max_screened": 0.5}, clear=True):
            pairs = sw.cell_pairs("isobaths", 100, resources=None)
        first = pairs[(pairs["cell"] == "0_0")].iloc[0]
        self.assertAlmostEqual(first["mm_W"], np.mean([10.5, 21.0]))

    def test_tables(self) -> None:
        pairs = sw.cell_pairs("isobaths", 100, resources=None)
        cells = sw.metrics_cells(pairs)
        few = cells[(cells["cell"] == "5_5") & (cells["subset"] == "all")]
        self.assertTrue(few["rmse"].isna().all())  # 1 pass < min_passes
        self.assertTrue((few["n"] == 1).all())
        groups = sw.metrics_groups(pairs)
        self.assertEqual(set(groups["by"]), {"set", "group", "goal"})
        whole = groups[(groups["by"] == "set") & (groups["estimate"] == "off_W") & (groups["subset"] == "all")]
        self.assertEqual(int(whole["n"].iloc[0]), 3)
        self.assertEqual(int(whole["cells"].iloc[0]), 2)

    def test_ranking_on_shared_cells(self) -> None:
        pairs = {name: sw.cell_pairs(name, 100, resources=None) for name in ("isobaths", "buoys")}
        ranking = sw.set_ranking(pairs, "W")
        self.assertEqual(set(ranking["set"]), {"isobaths", "buoys"})
        self.assertTrue((ranking.loc[ranking["subset"] == "all", "cells"] == 1).all())  # only 0_0 shared
        self.assertTrue((ranking.loc[ranking["subset"] == "all", "n"] == 2).all())

    def test_buoy_metrics(self) -> None:
        """The buoy cell gets the buoy at the pass time and the three comparisons."""
        t = pd.date_range(T0, periods=72, freq="h")
        record = xr.Dataset({"hs": (("time", "sites"), np.full((72, 1), 2.5))},
                            coords={"time": t, "sites": ["buoy_x"]})
        pairs = sw.cell_pairs("buoys", 100, resources=None)
        with mock.patch.object(sw.val, "buoys_with_hs", side_effect=lambda period, sites: sites), \
                mock.patch.object(sw.val, "load_buoy_observations", return_value=record):
            joined = sw.buoy_pairs(pairs)
            table = sw.buoy_metrics(pairs).set_index("comparison")
        np.testing.assert_allclose(joined["buoy_hs"], 2.5)
        self.assertEqual(set(table.index), {"swot~buoy", "mm_W~swot", "mm_W~buoy", "off_W~swot", "off_W~buoy"})
        self.assertAlmostEqual(table.loc["mm_W~buoy", "bias"], 2.5)  # 5.0 - 2.5
        self.assertAlmostEqual(table.loc["swot~buoy", "bias"], np.mean([2.0, 3.0]) - 2.5)

    def test_buoy_metrics_without_buoy_data(self) -> None:
        """No buoy has hs in the SWOT period: an empty table, not an error."""
        pairs = sw.cell_pairs("buoys", 100, resources=None)
        with mock.patch.object(sw.val, "buoys_with_hs", return_value=[]):
            self.assertTrue(sw.buoy_pairs(pairs).empty)
            self.assertTrue(sw.buoy_metrics(pairs).empty)


class TestCoverage(unittest.TestCase):
    def test_reasons(self) -> None:
        swot = pd.concat([_swot().assign(ok=True)] * 10, ignore_index=True)
        swot.loc[swot["cell"] == "5_5", "ok"] = [False] * 5 + [True] * 5
        extra = _cells().iloc[:1].assign(cell="9_9", i=9, j=9)
        cells = pd.concat([_cells(), extra], ignore_index=True)
        with mock.patch.object(sw, "cells", return_value=cells), mock.patch.object(
            sw, "swot_cells", return_value=swot
        ), mock.patch.dict(sw.SWOT, {"min_passes": 20, "max_screened": 0.25}, clear=True):
            table = sw.coverage().set_index("cell")
        self.assertEqual(table.loc["0_0", "reason"], "")  # 30 passes kept
        self.assertEqual(table.loc["5_5", "reason"], "screened")  # half screened
        self.assertEqual(table.loc["9_9", "reason"], "no pixels")
        self.assertEqual(int(table.loc["5_5", "screened"]), 5)

    def test_geojson_closed_rings(self) -> None:
        with mock.patch.object(sw, "grid", return_value=GRID):
            gj = sw.cells_geojson(_cells().assign(bias=[0.1, np.nan]))
        ring = gj["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual(len(ring), 5)
        self.assertEqual(ring[0], ring[-1])
        self.assertIsNone(gj["features"][1]["properties"]["bias"])


if __name__ == "__main__":
    unittest.main()
