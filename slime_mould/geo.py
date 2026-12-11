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
