"""Area of interest of the Okinawa case: one closed ring around the Okinawa island groups.

The group spans Okinawa Island (26.07-26.88 N, including the Kunigami north arm),
the Kerama islands, the northern islets (Ie, Izena and the 27.0 N islets,
Okinawa Prefecture) and the Kume Islands (Kumejima, Aguni, the Zamami islets).
The Kume islets cannot be left out: the strait between them and the SW Okinawa
coast is a 4-105 m coral-reef field (GEBCO 2026), so a ring around Okinawa
Island alone would cross it. The Kagoshima Amami islands at the NE corner
(Yoron-jima 128.42 E 27.04 N, the Wajima-chou group 128.6 E 27.4 N) are
excluded: they sit 30-50 km NE of the ring's north edge, in the deep strait.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon

logger = logging.getLogger("hywaves.okinawa_aoi")

UTM = "EPSG:32652"
LAND_BBOX = (126.4, 25.5, 129.4, 27.5)

# Kagoshima Amami islands inside LAND_BBOX: Yoron-jima (128.42 E, 27.04 N) and
# the Wajima-chou group (128.6-128.9 E, 27.2-27.6 N). Everything else in the
# box is Okinawa Prefecture.
KAGOSHIMA_CORNER = (128.3, 26.95)

# NOWPHAS gauges that must sit inside the ring (ExploreJapan/ryukyu_exposure.py).
GAUGES = {"Naha": (127.647778, 26.258056), "Nakagusuku Bay": (127.965278, 26.242222)}


def _island_cluster(land: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The Okinawa Prefecture islands: everything in the box but the Kagoshima corner."""
    pts = land.to_crs("EPSG:4326").geometry.representative_point()
    x, y = pts.x, pts.y
    cluster = land[~((x > KAGOSHIMA_CORNER[0]) & (y > KAGOSHIMA_CORNER[1]))]
    n_excl = len(land) - len(cluster)
    logger.info(
        "island cluster: %d polygons, %.0f km2 (%d excluded as Kagoshima)",
        len(cluster),
        cluster.to_crs(UTM).area.sum() / 1e6,
        n_excl,
    )
    return cluster


def draw_aoi(
    land_path: Path,
    buffer_km: float = 25.0,
    closing_km: float = 30.0,
    min_island_km2: float = 0.05,
) -> gpd.GeoDataFrame:
    """
    One polygon around the Okinawa island group (see the module docstring).

    The cluster polygons (>= ``min_island_km2``) are buffered by ``buffer_km``
    and closed (buffer + ``closing_km``, - ``closing_km``) into one ring. The
    NOWPHAS gauges of Naha and Nakagusuku Bay must be inside.

    Parameters
    ----------
    land_path : Path
        GSHHS full-resolution land polygons (L1).
    buffer_km, closing_km : float
        Ring offset from the islands (km) and the closing distance (km).
    min_island_km2 : float
        Rocks smaller than this are left out.

    Returns
    -------
    gpd.GeoDataFrame
        The AoI polygon (no holes) in EPSG:4326.
    """
    land = gpd.read_file(land_path, bbox=LAND_BBOX).to_crs(UTM)
    land = land[land.area > min_island_km2 * 1e6]
    cluster = _island_cluster(land)
    shape = cluster.union_all().buffer(buffer_km * 1e3, resolution=32)
    closing = closing_km * 1e3
    ring = shape.buffer(closing, resolution=32).buffer(-closing, resolution=32).simplify(500)
    if ring.geom_type != "Polygon":
        raise ValueError(f"the AoI is not one polygon: {ring.geom_type}")
    for name, (lon, lat) in GAUGES.items():
        point = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(UTM).iloc[0]
        if not ring.contains(point):
            raise ValueError(f"gauge {name} is not inside the AoI")
    logger.info("AoI: perimeter %.0f km, area %.0f km2", ring.exterior.length / 1e3, ring.area / 1e6)
    return gpd.GeoDataFrame({"name": ["Okinawa"]}, geometry=[Polygon(ring.exterior)], crs=UTM).to_crs("EPSG:4326")
