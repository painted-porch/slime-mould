"""
The dish the slime mould spreads over, as a fine random mesh of thin tubes.

With a :class:`slime_mould.geo.Land`, the dish is cut to the land, as the
paper's arena was: random points fall only on land, and tubes that would
cross water are left out.

Tero et al. (2010) started their simulation from "a randomly meshed lattice
with a relatively fine spacing" over the arena, without giving its size. Here
the mesh is a Delaunay triangulation of the cities plus random points spread
uniformly over the cities' convex hull, so every city is a node of the mesh.
The paper's arena was bounded by the coastline, which this mesh does not have.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from slime_mould.networks import delaunay_pairs

if TYPE_CHECKING:
    from slime_mould.geo import Land


def random_mesh(cities: NDArray[np.float64], extra: int, rng: np.random.Generator,
                land: Land | None = None) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """
    Return a mesh over the cities' convex hull: the cities come first, then ``extra`` random points.

    Parameters
    ----------
    cities : array of float, shape (k, 2)
        The cities.
    extra : int
        Random points added inside the hull.
    rng : numpy.random.Generator
        The draws.
    land : Land, optional
        When given, the extra points fall only on land and tubes that cross water are dropped.

    Returns
    -------
    tuple
        The points (cities first) and the edges as pairs of point indices.
    """
    hull = Delaunay(cities)
    low, high = cities.min(axis=0), cities.max(axis=0)
    found: list[NDArray[np.float64]] = []
    while sum(len(f) for f in found) < extra:
        draw = rng.uniform(low, high, size=(extra, 2))
        keep = hull.find_simplex(draw) >= 0
        if land is not None:
            keep &= land.on_land(draw)
        found.append(draw[keep])
    points = np.vstack([cities, np.vstack(found)[:extra]])
    pairs = delaunay_pairs(points)
    if land is not None:
        pairs = [(i, j) for i, j in pairs if land.link_on_land(points[i], points[j])]
    edges = np.array(pairs, dtype=np.int64)
    return points, edges


def land_links(cities: NDArray[np.float64], land: Land) -> list[tuple[int, int]]:
    """Return the links between neighbouring cities (Delaunay) that do not cross water."""
    return [(i, j) for i, j in delaunay_pairs(cities) if land.link_on_land(cities[i], cities[j])]
