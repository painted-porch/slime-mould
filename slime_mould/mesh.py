"""
The dish the slime mould spreads over, as a fine random mesh of thin tubes.

Tero et al. (2010) started their simulation from "a randomly meshed lattice
with a relatively fine spacing" over the arena, without giving its size. Here
the mesh is a Delaunay triangulation of the cities plus random points spread
uniformly over the cities' convex hull, so every city is a node of the mesh.
The paper's arena was bounded by the coastline, which this mesh does not have.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from slime_mould.networks import delaunay_pairs


def random_mesh(cities: NDArray[np.float64], extra: int,
                rng: np.random.Generator) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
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
        found.append(draw[hull.find_simplex(draw) >= 0])
    points = np.vstack([cities, np.vstack(found)[:extra]])
    edges = np.array(delaunay_pairs(points), dtype=np.int64)
    return points, edges
