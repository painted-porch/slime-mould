"""
Placing the paper's drawing on a real map of the Kanto region.

The paper gives its 33 city positions only as a drawing (Fig. 2) and does not
name the cities. Some can be recognised with confidence from the drawing's
shape and its rail network: Tokyo at the hub, Odawara at the south-west end of
the coastal line, Choshi at the eastern tip, Tateyama at the tip of the Boso
peninsula, and so on. :data:`ANCHORS` lists those, each with the latitude and
longitude of the city's main station, from general knowledge, good to about a
kilometre. An affine map (shift, scale, stretch and turn) fitted to the
anchors carries every point of the drawing onto the map; how far each anchor
lands from its real position (:func:`fit`) shows whether the identifications
hang together.

Maps are drawn in a plane where one unit is one degree of latitude and the
longitude is shrunk by the cosine of the region's latitude, so distances look
right.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

#: City number in the drawing -> (name, latitude, longitude of the main station).
ANCHORS: dict[int, tuple[str, float, float]] = {
    15: ("Tokyo", 35.681, 139.767),
    0: ("Odawara", 35.256, 139.155),
    16: ("Choshi", 35.735, 140.827),
    7: ("Tateyama", 34.997, 139.870),
    28: ("Takasaki", 36.322, 139.013),
    29: ("Maebashi", 36.383, 139.073),
    24: ("Mito", 36.371, 140.476),
    3: ("Chiba", 35.613, 140.113),
    8: ("Kisarazu", 35.381, 139.926),
    22: ("Kumagaya", 36.139, 139.390),
    19: ("Narita", 35.776, 140.318),
    12: ("Hachioji", 35.656, 139.339),
    10: ("Fujisawa", 35.339, 139.487),
    26: ("Omiya", 35.906, 139.624),
    25: ("Tsuchiura", 36.078, 140.206),
    23: ("Oyama", 36.313, 139.807),
    30: ("Kiryu", 36.412, 139.333),
    21: ("Ashikaga", 36.333, 139.453),
}
#: The latitude whose cosine shrinks longitude in the drawing plane.
LATITUDE = 35.7
KM_PER_DEGREE = 111.2


@dataclass(frozen=True)
class GeoFit:
    """
    An affine map from the drawing's coordinates to longitude and latitude.

    Attributes
    ----------
    matrix : array of float, shape (3, 2)
        ``[x, y, 1] @ matrix`` gives ``[longitude, latitude]``.
    misses_km : dict
        For each anchor, how far its fitted position lies from its real one, in kilometres.
    """

    matrix: NDArray[np.float64]
    misses_km: dict[int, float]

    def lonlat(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the points' longitudes and latitudes."""
        out: NDArray[np.float64] = np.column_stack([points, np.ones(len(points))]) @ self.matrix
        return out


def fit(cities: NDArray[np.float64]) -> GeoFit:
    """Fit the affine map from the drawing to longitude and latitude by least squares over the anchors."""
    index = sorted(ANCHORS)
    drawn = np.column_stack([cities[index], np.ones(len(index))])
    real = np.array([[ANCHORS[i][2], ANCHORS[i][1]] for i in index])
    matrix, *_ = np.linalg.lstsq(drawn, real, rcond=None)
    fitted = drawn @ matrix
    misses = {i: round(float(np.linalg.norm(plane(fitted[k:k + 1]) - plane(real[k:k + 1]))) * KM_PER_DEGREE, 2)
              for k, i in enumerate(index)}
    return GeoFit(matrix, misses)


def plane(lonlat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return points in the drawing plane: longitude shrunk by the cosine of the region's latitude, latitude."""
    out: NDArray[np.float64] = np.column_stack([lonlat[:, 0] * np.cos(np.radians(LATITUDE)), lonlat[:, 1]])
    return out


def coastline(shapefile_path: Path, west: float = 138.4, east: float = 141.4, south: float = 34.4,
              north: float = 37.2) -> list[NDArray[np.float64]]:
    """
    Return the coastline's pieces inside a box, each as an array of longitude and latitude.

    Parameters
    ----------
    shapefile_path : Path
        Natural Earth's ``ne_10m_coastline.shp`` (public domain, naturalearthdata.com).
    """
    import shapefile

    pieces: list[NDArray[np.float64]] = []
    for shape in shapefile.Reader(str(shapefile_path)).shapes():
        x0, y0, x1, y1 = shape.bbox
        if x1 < west or x0 > east or y1 < south or y0 > north:
            continue
        points = np.array(shape.points)
        parts = [*shape.parts, len(points)]
        for a, b in pairwise(parts):
            piece = points[a:b]
            inside = ((piece[:, 0] >= west) & (piece[:, 0] <= east) & (piece[:, 1] >= south)
                      & (piece[:, 1] <= north))
            if inside.any():
                pieces.append(piece)
    return pieces


class Land:
    """
    Which points of the paper's drawing lie on land, by Honshu's coastline.

    The paper's arena was bounded by the coastline and lit over water, so the
    slime mould could not grow across Tokyo Bay. Honshu's coastline in Natural
    Earth's 10 m data is one closed ring; a point is on land when it lies inside
    it. Cities sit on the coast, and the fitted positions miss their stations
    by up to about 4 km, so any point within ``city_margin_km`` of a city also
    counts as land.

    Parameters
    ----------
    ring : array of float
        The coast as a closed ring of longitudes and latitudes; inside is land.
    geo : GeoFit
        The drawing's placement on the map.
    cities : array of float
        The cities in drawing coordinates.
    city_margin_km : float
        The distance from a city within which a point counts as land.
    """

    def __init__(self, ring: NDArray[np.float64], geo: GeoFit, cities: NDArray[np.float64],
                 city_margin_km: float = 5.0) -> None:
        from matplotlib.path import Path as Outline

        self.outline = Outline(ring)
        self.geo = geo
        self.city_plane = plane(geo.lonlat(cities))
        self.margin = city_margin_km / KM_PER_DEGREE

    @classmethod
    def from_coastline(cls, shapefile_path: Path, geo: GeoFit, cities: NDArray[np.float64],
                       city_margin_km: float = 5.0) -> Land:
        """Build the land from Natural Earth's coastline: Honshu's closed ring, the one around Tokyo."""
        import shapefile

        rings = [np.array(s.points) for s in shapefile.Reader(str(shapefile_path)).shapes()
                 if s.bbox[0] < 139.7 < s.bbox[2] and s.bbox[1] < 35.7 < s.bbox[3]]
        closed = [r for r in rings if np.allclose(r[0], r[-1])]
        if len(closed) != 1:
            raise ValueError(f"expected Honshu's coastline as one closed ring around Tokyo, found {len(closed)}")
        return cls(closed[0], geo, cities, city_margin_km)

    def on_land(self, points: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return, for each point in drawing coordinates, whether it is on land or close to a city."""
        lonlat = self.geo.lonlat(points)
        inside = self.outline.contains_points(lonlat)
        near = np.linalg.norm(plane(lonlat)[:, None, :] - self.city_plane[None, :, :], axis=2).min(axis=1)
        out: NDArray[np.bool_] = inside | (near <= self.margin)
        return out

    def link_on_land(self, a: NDArray[np.float64], b: NDArray[np.float64], samples: int = 24) -> bool:
        """Return whether the straight tube between two points stays on land all the way."""
        t = np.linspace(0.0, 1.0, samples + 2)[1:-1, None]
        return bool(self.on_land(a[None, :] * (1 - t) + b[None, :] * t).all())
