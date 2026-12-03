"""Case layer of the breaking-ceiling check (utils.breaking), on synthetic points."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from utils import breaking as br


def _points(n: int = 400) -> xr.Dataset:
    """Three sites: a 5 m one whose ceiling falls with s, a 20 m one, and one that never breaks."""
    rng = np.random.default_rng(0)
    s = rng.uniform(0.005, 0.04, (n, 3))
    y = 0.8 - 6.0 * s + rng.uniform(-0.15, 0.0, (n, 3))
    dw = np.where(rng.uniform(size=(n, 3)) < 0.5, 10.0, 0.0)
    dw[:, 2] = 0.0
    return xr.Dataset(
        {"s": (("point", "sites"), s), "y": (("point", "sites"), y), "dw": (("point", "sites"), dw),
         "tp": (("point", "sites"), np.full((n, 3), 8.0))},
        coords={"sites": ["a", "b", "c"], "site_label": ("sites", ["5m", "20m", "10m"]),
                "site_mesh_depth": ("sites", [5.0, 20.0, 10.0])},
    )


class TestFit(unittest.TestCase):
    def setUp(self) -> None:
        self.fits = br.fit(_points(), "tanh", dw_min=1.0, min_points=20)

    def test_sites_without_breaking_get_no_fit(self) -> None:
        self.assertEqual(self.fits.loc["c", "n"], 0)
        self.assertTrue(np.isnan(self.fits.loc["c", "lift"]))

    def test_ceiling_falls_with_s_and_lift_holds_every_point(self) -> None:
        points = _points()
        fitted = self.fits.loc[["a", "b"]]
        low, high = br.ceiling_at(fitted, np.array([0.01, 0.035]))
        self.assertTrue(np.all(high < low))
        for k, site in enumerate(["a", "b"]):
            brk = points["dw"].values[:, k] > 1.0
            ceiling = br.ceiling_at(fitted.loc[[site]], points["s"].values[brk, k], lifted=True)[:, 0]
            self.assertTrue(np.all(points["y"].values[brk, k] <= ceiling + 1e-9))

    def test_labels_only_fitted_groups_shallowest_first(self) -> None:
        self.assertEqual(br.labels(self.fits), ["5m", "20m"])


if __name__ == "__main__":
    unittest.main()
