"""Mesh of the DeltaEbro case: the land (ICGC coast where it exists), the cut along the ICGC
coastline and the delta-front zones.

The sea domain and the size cap: :mod:`bluemath_tk.topo_bathy.mesh_domain`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio.features
import rioxarray
import shapely
from shapely.geometry import Polygon, shape

logger = logging.getLogger("hywaves.deltaebro_mesh")

# Around the delta (lon, lat): from the root of the Fangar spit (north) to the Alfacs
# mouth (south), generous offshore (the depth limits each zone); the landward side
# crosses the delta plain. Both bays are inside.
DELTA_POLYGON = [
    (0.705, 40.812), (0.850, 40.800), (0.970, 40.760), (0.970, 40.600), (0.800, 40.480),
    (0.600, 40.480), (0.585, 40.585), (0.600, 40.650), (0.700, 40.700),
]
# Largest element size (m) and the depth (m, MSL) a zone reaches.
REFINEMENT_ZONES: dict[str, dict] = {
    "DeltaFront": {"h_max": 50.0, "min_elevation": -10.0},
    "DeltaFront_band": {"h_max": 100.0, "min_elevation": -15.0},
}


def _polygons(mask: np.ndarray, transform, crs) -> gpd.GeoSeries:
    shapes = rasterio.features.shapes(mask.astype("uint8"), mask=mask, transform=transform)
    return gpd.GeoSeries([shape(g) for g, _ in shapes], crs=crs)


def icgc_land(icgc_tif: Path, bounds: tuple[float, float, float, float], overview: int = 3) -> tuple[gpd.GeoDataFrame, Polygon]:
    """
    Land of the ICGC topobathymetric model (elevation > 0) and its footprint.

    Parameters
    ----------
    icgc_tif : Path
        ICGC model (1 m, EPSG:25831, orthometric heights = MSL).
    bounds : tuple
        ``(lon_min, lat_min, lon_max, lat_max)`` to read.
    overview : int
        Overview level read (3 = 16 m).

    Returns
    -------
    land : geopandas.GeoDataFrame
        Land polygons (EPSG:4326).
    footprint : Polygon
        Where the model has data (EPSG:4326), holes dropped.
    """
    z = rioxarray.open_rasterio(icgc_tif, overview_level=overview, masked=True).squeeze(drop=True)
    z = z.rio.clip_box(*bounds, crs="EPSG:4326")
    valid = np.isfinite(z.values)
    transform = z.rio.transform()
    half_pixel = abs(transform.a) / 2  # smooth the pixel steps before reprojecting
    land = _polygons(valid & (z.values > 0), transform, z.rio.crs).simplify(half_pixel).make_valid()
    land = land[land.area > 0].to_crs("EPSG:4326").make_valid()
    footprint = _polygons(valid, transform, z.rio.crs).simplify(half_pixel).make_valid().to_crs("EPSG:4326").union_all()
    footprint = shapely.MultiPolygon([Polygon(p.exterior) for p in getattr(footprint, "geoms", [footprint])])
    logger.info("ICGC land: %d polygons", len(land))
    return gpd.GeoDataFrame(geometry=land), shapely.make_valid(footprint)


def coast_land(gshhs_path: Path, icgc_tif: Path, aoi: Polygon, overview: int = 3) -> gpd.GeoDataFrame:
    """
    Land of the case: the ICGC land inside its footprint, GSHHS outside it.

    GSHHS predates the 2022 ICGC surveys of the delta (river mouth, El Fangar spit).

    Parameters
    ----------
    gshhs_path : Path
        GSHHS full-resolution land polygons (L1).
    icgc_tif : Path
        ICGC topobathymetric model.
    aoi : Polygon
        AoI (EPSG:4326); land is built over its bounds.
    overview : int
        ICGC overview level (3 = 16 m).

    Returns
    -------
    geopandas.GeoDataFrame
        Land polygons (EPSG:4326).
    """
    bounds = aoi.bounds
    gshhs = gpd.read_file(gshhs_path, bbox=bounds).make_valid().clip(bounds)
    land, footprint = icgc_land(icgc_tif, bounds, overview)
    outside = gshhs.geometry.difference(footprint)
    merged = gpd.GeoSeries([outside.union_all(), land.union_all()], crs="EPSG:4326").union_all()
    return gpd.GeoDataFrame(geometry=[shapely.make_valid(merged)], crs="EPSG:4326").explode(ignore_index=True)


def cut_along_coastline(sea: Polygon, coastline: Path, crs: str, min_hole_km2: float = 0.0) -> Polygon:
    """
    The sea reached from offshore without crossing the ICGC coastline.

    The raster land of :func:`coast_land` (16 m) misses the dykes of the La Banya
    salt pans and leaves the last ~2 km of the Ebro open; the ICGC coastline
    (vector, 2022-2024) closes both. The sea is split along the line (1 m wide)
    and the largest piece kept.

    Parameters
    ----------
    sea : Polygon
        Sea domain in *crs* (:func:`bluemath_tk.topo_bathy.mesh_domain.sea_domain`).
    coastline : Path
        ICGC coastline (``batimetria-v2r1-linia-costa-*.shp``).
    crs : str
        CRS of *sea*.
    min_hole_km2 : float
        Smallest hole kept (the line rings detached breakwaters).

    Returns
    -------
    Polygon
        The open-sea piece.
    """
    line = gpd.read_file(coastline).to_crs(crs).clip(sea.bounds).union_all()
    pieces = shapely.make_valid(sea.difference(line.buffer(0.5)))
    pieces = [p for p in getattr(pieces, "geoms", [pieces]) if p.geom_type == "Polygon"]
    kept = max(pieces, key=lambda p: p.area)
    kept = Polygon(kept.exterior, [h for h in kept.interiors if Polygon(h).area >= min_hole_km2 * 1e6])
    logger.info("coastline cut: %.2f km2 of sea dropped", (sea.area - kept.area) / 1e6)
    return kept


def refinement_zones(topobathy_tif: Path) -> gpd.GeoDataFrame:
    """
    The delta-front zones: sea inside :data:`DELTA_POLYGON` down to each zone's depth.

    Parameters
    ----------
    topobathy_tif : Path
        Merged topobathy (notebook 01, EPSG:4326, MSL).

    Returns
    -------
    geopandas.GeoDataFrame
        ``name``, ``h_max`` and the polygon (EPSG:4326, holes dropped, pieces
        under 0.1 km² dropped).
    """
    delta = Polygon(DELTA_POLYGON)
    z = rioxarray.open_rasterio(topobathy_tif).squeeze(drop=True).rio.clip_box(*delta.bounds)
    rows = []
    for name, zone in REFINEMENT_ZONES.items():
        mask = (z.values >= zone["min_elevation"]) & (z.values < 0)
        pieces = _polygons(mask, z.rio.transform(), "EPSG:4326").intersection(delta)
        utm_area = pieces.to_crs("EPSG:32631").area
        pieces = [Polygon(p.exterior) for p in pieces[utm_area > 1e5].explode() if p.area > 0]
        rows.append({"name": name, "h_max": zone["h_max"], "geometry": shapely.union_all(pieces).buffer(0)})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")
