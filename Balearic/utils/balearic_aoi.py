"""Area of interest of the Balearic case: one closed ring around the archipelago."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon

logger = logging.getLogger("hywaves.balearic_aoi")

UTM = "EPSG:32631"
LAND_BBOX = (0.9, 38.4, 4.6, 40.3)
CALA_MILLOR = (3.383, 39.596)
BUOYS = {"Dragonera": (2.10, 39.56), "Capdepera": (3.48, 39.65), "Mahon": (4.42, 39.71)}


def draw_aoi(
    land_path: Path,
    buffer_km: float = 20.0,
    pitiusas_km: float = 30.0,
    cala_millor_km: float = 45.0,
    buoy_km: float = 10.0,
    closing_km: float = 45.0,
    min_island_km2: float = 0.05,
) -> gpd.GeoDataFrame:
    """
    One polygon around all the islands, tight across the inner channels.

    Islands (GSHHS) buffered by ``buffer_km`` (``pitiusas_km`` west of 1.7°E,
    where the shelf is wide), joined with a circle of ``cala_millor_km`` around
    Cala Millor (sea on its whole exposure) and of ``buoy_km`` around the deep
    buoys, then closed (buffer + ``closing_km``, - ``closing_km``) into one ring.

    Parameters
    ----------
    land_path : Path
        GSHHS full-resolution land polygons (L1).
    buffer_km, pitiusas_km, cala_millor_km, buoy_km, closing_km : float
        Distances (km), see above.
    min_island_km2 : float
        Rocks smaller than this are left out.

    Returns
    -------
    gpd.GeoDataFrame
        The AoI polygon (no holes) in EPSG:4326.
    """

    land = gpd.read_file(land_path, bbox=LAND_BBOX).to_crs(UTM)
    land = land[land.area > min_island_km2 * 1e6]
    west = land[land.to_crs("EPSG:4326").representative_point().x < 1.7]
    points = gpd.GeoSeries(
        [Point(CALA_MILLOR), *(Point(xy) for xy in BUOYS.values())], crs="EPSG:4326"
    ).to_crs(UTM)

    shape = land.union_all().buffer(buffer_km * 1e3, resolution=32)
    shape = shape.union(west.union_all().buffer(pitiusas_km * 1e3, resolution=32))
    shape = shape.union(points.iloc[0].buffer(cala_millor_km * 1e3, resolution=64))
    for point in points.iloc[1:]:
        shape = shape.union(point.buffer(buoy_km * 1e3))
    closing = closing_km * 1e3
    ring = shape.buffer(closing, resolution=32).buffer(-closing, resolution=32).simplify(500)
    if ring.geom_type != "Polygon":
        raise ValueError(f"the AoI is not one polygon: {ring.geom_type}")
    logger.info("AoI: perimeter %.0f km, area %.0f km2", ring.exterior.length / 1e3, ring.area / 1e6)
    return gpd.GeoDataFrame({"name": ["Balearic"]}, geometry=[Polygon(ring.exterior)], crs=UTM).to_crs("EPSG:4326")
