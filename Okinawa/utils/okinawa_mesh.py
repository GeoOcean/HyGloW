"""Mesh of the Okinawa case: the Naha and Nakagusuku refinement zones.

The sea domain and the size cap: :mod:`bluemath_tk.topo_bathy.mesh_domain`.
"""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Polygon

# Refinement zones (lon, lat vertices; they may cross land, the mesh only sees the sea)
# and the largest element size (m) inside each. The NOWPHAS gauges (ExploreJapan) sit
# on these reef flats: Naha (127.6478, 26.2581) and Nakagusuku Bay (127.9653, 26.2422).
REFINEMENT_ZONES: dict[str, dict] = {
    # The Naha reef flat, along the SW coast out to ~15 m depth (~2 km):
    # the gauge and its SW-facing flat.
    "Naha": {
        "h_max": 40.0,
        "vertices": [
            (127.615, 26.210), (127.590, 26.262), (127.720, 26.322), (127.745, 26.300),
        ],
    },
    # The band in front of Naha out to ~5 km, where the swells refract round the
    # Kerama strait mouth.
    "Naha_band": {
        "h_max": 120.0,
        "vertices": [
            (127.555, 26.195), (127.540, 26.295), (127.755, 26.370), (127.780, 26.325),
        ],
    },
    # Nakagusuku Bay and its eastern flat, out to ~15 m depth (~2 km):
    # the bay, the gauge on the flat east of it, and the islets beyond.
    "Nakagusuku": {
        "h_max": 40.0,
        "vertices": [
            (127.885, 26.205), (127.880, 26.300), (128.000, 26.325), (128.080, 26.310),
            (128.075, 26.240), (128.020, 26.195), (127.940, 26.190),
        ],
    },
    # The band around the bay out to ~5 km: the waves entering and refracting
    # through the bay mouth.
    "Nakagusuku_band": {
        "h_max": 120.0,
        "vertices": [
            (127.845, 26.165), (127.835, 26.340), (128.030, 26.375), (128.150, 26.345),
            (128.140, 26.215), (128.050, 26.145), (127.930, 26.130),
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