"""Mesh of the Balearic case: the Cala Millor refinement zones.

The sea domain and the size cap: :mod:`bluemath_tk.topo_bathy.mesh_domain`.
"""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Polygon

# Refinement zones (lon, lat vertices; they may cross land, the mesh only sees the sea)
# and the largest element size (m) inside each. Drawn on the merged raster (notebook 02).
REFINEMENT_ZONES: dict[str, dict] = {
    # The Cala Millor bay, Punta de n'Amer to Cala Bona, out to ~15 m depth (~1 km):
    # sandbar-scale maps; the SOCIB surveys (notebook 01) reach ~13 m.
    "CalaMillor": {
        "h_max": 20.0,
        "vertices": [
            (3.380, 39.588), (3.395, 39.583), (3.405, 39.579), (3.404, 39.595),
            (3.406, 39.615), (3.411, 39.632), (3.398, 39.638), (3.380, 39.620),
        ],
    },
    # Sa Coma to Costa dels Pins, out to ~30-40 m depth: waves refracting into the bay.
    "CalaMillor_band": {
        "h_max": 50.0,
        "vertices": [
            (3.365, 39.552), (3.420, 39.552), (3.442, 39.585), (3.446, 39.625),
            (3.470, 39.660), (3.440, 39.668), (3.400, 39.645), (3.360, 39.585),
        ],
    },
}


def refinement_zones() -> gpd.GeoDataFrame:
    """Refinement zones (``name``, ``h_max``) as polygons in EPSG:4326."""

    return gpd.GeoDataFrame(
        {"name": list(REFINEMENT_ZONES), "h_max": [z["h_max"] for z in REFINEMENT_ZONES.values()]},
        geometry=[Polygon(z["vertices"]) for z in REFINEMENT_ZONES.values()],
        crs="EPSG:4326",
    )
