"""Area of interest of the DeltaEbro case: a coast-normal box from Altafulla to Alcossebre.

The box (:func:`coast_normal_box`) also carries the goals (notebook 04); the AoI
(:func:`draw_aoi`) is its sea plus a strip of land.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import Point, Polygon

logger = logging.getLogger("hywaves.deltaebro_aoi")

UTM = "EPSG:32631"
LAND_BBOX = (-0.3, 39.6, 2.4, 41.5)
# Coast anchors (lon, lat) of the lateral sides and their bearing (deg from North,
# clockwise), normal to the local coast; drawn on EMODnet (notebook 01).
NORTH = {"anchor": (1.38, 41.135), "bearing": 155.0}  # Altafulla, ~15 km NE of Tarragona
SOUTH = {"anchor": (0.28, 40.255), "bearing": 125.0}  # Alcossebre, ~15 km SW of Peniscola


def _along(xy: np.ndarray, bearing: float, distance_m: float) -> np.ndarray:
    angle = np.radians(bearing)
    return xy + distance_m * np.array([np.sin(angle), np.cos(angle)])


def coast_normal_box(north_km: float = 55.0, south_km: float = 70.0, inland_km: float = 20.0) -> Polygon:
    """
    The box of the case: lateral sides normal to the coast, offshore side joining their ends.

    The lateral sides start at the coast anchors (:data:`NORTH`, :data:`SOUTH`) and
    run for ``north_km`` and ``south_km``; the landward side lies ``inland_km`` behind
    the anchors. Notebook 04 places the goals along it, with the landward side far
    enough inland to be all land. The sides are split every 1 km: a goal's sector
    opens 180° plus half the turns at the ends of its segment, so only the corners
    widen it.

    Returns
    -------
    Polygon
        The box in EPSG:4326.
    """

    anchors = gpd.GeoSeries([Point(NORTH["anchor"]), Point(SOUTH["anchor"])], crs="EPSG:4326").to_crs(UTM)
    north, south = (np.array(p.coords[0]) for p in anchors)
    box = Polygon(
        [
            _along(north, NORTH["bearing"] + 180, inland_km * 1e3),
            _along(north, NORTH["bearing"], north_km * 1e3),
            _along(south, SOUTH["bearing"], south_km * 1e3),
            _along(south, SOUTH["bearing"] + 180, inland_km * 1e3),
        ]
    )
    box = shapely.segmentize(box, 1000.0)  # 1 km sides: the goal sectors follow the local side
    return gpd.GeoSeries([box], crs=UTM).to_crs("EPSG:4326").iloc[0]


def draw_aoi(
    land_path: Path,
    north_km: float = 55.0,
    south_km: float = 70.0,
    inland_km: float = 1.0,
    min_channel_m: float = 400.0,
) -> gpd.GeoDataFrame:
    """
    The sea between the two lateral sides, out past the shelf break, plus a strip of land.

    The lateral sides start at the coast anchors and run normal to the coast for
    ``north_km`` and ``south_km``; the offshore side joins their ends. The sea of
    that box (GSHHS land removed, channels narrower than ``min_channel_m`` closed:
    the Ebro and the harbours) is buffered ``inland_km`` into the land, so the mesh
    (notebook 02: AoI minus land) follows the GSHHS coast and stops at the river
    mouth.

    Parameters
    ----------
    land_path : Path
        GSHHS full-resolution land polygons (L1).
    north_km, south_km : float
        Length of the lateral sides (km).
    inland_km : float
        Margin of the AoI over the land (km).
    min_channel_m : float
        Sea channels narrower than this are left out.

    Returns
    -------
    gpd.GeoDataFrame
        The AoI polygon (no holes) in EPSG:4326.
    """

    land = gpd.read_file(land_path, bbox=LAND_BBOX).make_valid().clip(LAND_BBOX)  # Eurasia: Inf in UTM
    land = shapely.make_valid(land.to_crs(UTM).union_all())
    box = gpd.GeoSeries([coast_normal_box(north_km, south_km)], crs="EPSG:4326").to_crs(UTM).iloc[0]
    sea = box.difference(land)
    half = min_channel_m / 2
    sea = sea.buffer(-half).buffer(half)
    sea = max(getattr(sea, "geoms", [sea]), key=lambda p: p.area)
    aoi = Polygon(sea.buffer(inland_km * 1e3).intersection(box).exterior)
    logger.info("AoI: %.0f km2", aoi.area / 1e6)
    return gpd.GeoDataFrame({"name": ["DeltaEbro"]}, geometry=[aoi], crs=UTM).to_crs("EPSG:4326")
