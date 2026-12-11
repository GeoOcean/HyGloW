"""Every tab, map and panel renders for every catalog case and snapshot (no browser).

Run from ``GUI/``: ``python -m unittest discover -s tests -t .``
"""

from __future__ import annotations

import unittest

import dash_bootstrap_components as dbc

from hywaves_gui import callbacks as cb
from hywaves_gui import layout
from hywaves_gui.loaders import (
    case_versions,
    load_aoi,
    load_case,
    load_case_config,
    load_catalog,
    load_goals,
    load_isobaths,
    load_observations,
    load_output_sites,
    load_swot_cells,
    region_bounds,
)
from hywaves_gui.map_figure import build_map

TABS = {
    "goals": cb._render_goals_validation,
    "metamodel": cb._render_metamodel_validation,
    "buoys": cb._render_buoy_validation,
    "depth_cap": cb._render_depth_cap,
}


def _case_ids() -> list[str]:
    return [i for case in load_catalog() for i in [case["id"], *(v["id"] for v in case_versions(case))]]


class TestRender(unittest.TestCase):
    def test_every_tab_renders(self) -> None:
        for case_id in _case_ids():
            case = load_case(case_id)
            for name, render in TABS.items():
                with self.subTest(case=case_id, tab=name):
                    render(case)

    def test_latest_portals_have_charts_not_alerts(self) -> None:
        for case in load_catalog():
            for name, render in TABS.items():
                with self.subTest(case=case["id"], tab=name):
                    out = render(case)
                    self.assertNotIsInstance(out, dbc.Alert, getattr(out, "children", ""))

    def test_case_map_and_panels(self) -> None:
        for case_id in _case_ids():
            with self.subTest(case=case_id):
                case = load_case(case_id)
                config = load_case_config(case)
                goals, buoys, aoi = load_goals(case), load_observations(case), load_aoi(case)
                fig = build_map(goals, buoys, region_bounds(case, config, goals, buoys, aoi), case_id=case_id,
                                aoi=aoi, isobaths=load_isobaths(case), output_sites=load_output_sites(case),
                                swot=load_swot_cells(case))
                self.assertEqual(fig.layout.uirevision, case_id)
                layout.case_panel(case, config)
                layout.legend_rows(config)

    def test_world_map_visibility_does_not_leak_between_calls(self) -> None:
        first, indices = cb._world_map_with({"cases"})
        cb._world_map_with(set())
        self.assertTrue(all(first["data"][i]["visible"] for i in indices["cases"]))


if __name__ == "__main__":
    unittest.main()
