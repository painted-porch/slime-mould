"""
Transport networks and the three measures Tero et al. (2010) scored them on.

A network is a set of points joined by links. Some points are cities (food
sources, in the slime mould's case); others are junctions where tubes or tracks
meet between cities. Every link has a length.

The measures, each compared with the minimum spanning tree (MST) of the same
cities, the shortest network that connects them all:

- Cost (``TL``): the total length of all links, as a multiple of the MST's.
- Transport efficiency (``MD``): the mean shortest distance through the
  network between every pair of cities, as a multiple of the same mean through
  the MST. Below 1 means trips are shorter than on the MST.
- Fault tolerance (``FT``): the chance that the network still connects every
  city after one link fails, the failing link chosen with a chance
  proportional to its length (see :meth:`Network.fault_tolerance`). The MST
  scores 0, since every one of its links is the only route between two parts
  of it.

The paper names its normalised measures ``TLMST``, ``MDMST`` and ``FTMST``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
from scipy.spatial import Delaunay


@dataclass(frozen=True)
class Network:
    """
    Points joined by links.

    Attributes
    ----------
    points : array of float, shape (n, 2)
        Every point's position.
    cities : tuple of int
        Which points are cities; the rest are junctions.
    links : tuple of tuple
        ``(i, j, length)`` for every link between points ``i`` and ``j``.
    """

    points: NDArray[np.float64]
    cities: tuple[int, ...]
    links: tuple[tuple[int, int, float], ...]

    def total_length(self) -> float:
        """Return the total length of all links."""
        return float(sum(length for _, _, length in self.links))

    def _matrix(self, skip: int | None = None) -> coo_matrix:
        kept = [link for k, link in enumerate(self.links) if k != skip]
        n = len(self.points)
        if not kept:
            return coo_matrix((n, n))
        rows = [i for i, _, _ in kept] + [j for _, j, _ in kept]
        cols = [j for _, j, _ in kept] + [i for i, _, _ in kept]
        data = [length for _, _, length in kept] * 2
        return coo_matrix((data, (rows, cols)), shape=(n, n))

    def connects_all_cities(self, skip: int | None = None) -> bool:
        """Return whether every city can reach every other, optionally with one link removed."""
        _, labels = connected_components(self._matrix(skip), directed=False)
        return len({int(labels[c]) for c in self.cities}) == 1

    def mean_city_distance(self) -> float:
        """
        Return the mean shortest distance through the network over every pair of cities.

        Raises
        ------
        ValueError
            If some pair of cities is not connected.
        """
        distances = shortest_path(self._matrix().tocsr(), directed=False, indices=list(self.cities))
        among = distances[:, list(self.cities)]
        pairs = among[np.triu_indices(len(self.cities), k=1)]
        if not np.all(np.isfinite(pairs)):
            raise ValueError("the network does not connect every pair of cities")
        return float(pairs.mean())

    def fault_tolerance(self, by_length: bool = True) -> float:
        """
        Return the chance that every city stays connected when one link fails.

        Parameters
        ----------
        by_length : bool
            True (the default): the failure strikes a point chosen uniformly along the whole network, so a link
            fails with a chance proportional to its length. False: every link is equally likely to fail.

        Notes
        -----
        The paper defines fault tolerance as the probability of disconnecting part of the network with the
        failure of a single link, without saying how the link is chosen. Weighting by length reproduces both
        figures it reports for networks in its Fig. 2: 3.4% of failures disconnect the rail network (paper: 4%)
        and 14.5% the slime mould network (paper: 14 +- 4% for illuminated networks). Counting links equally
        gives 6.9% for the rail network.
        """
        if not self.links:
            return 0.0
        weights = [length if by_length else 1.0 for _, _, length in self.links]
        survives = sum(w for k, w in enumerate(weights) if self.connects_all_cities(skip=k))
        return float(survives / sum(weights))


def city_network(cities: NDArray[np.float64], pairs: list[tuple[int, int]]) -> Network:
    """Return a network whose points are all cities, linked by straight lines between the given pairs."""
    links = tuple((i, j, float(np.linalg.norm(cities[i] - cities[j]))) for i, j in pairs)
    return Network(np.asarray(cities, dtype=np.float64), tuple(range(len(cities))), links)


def mst_pairs(cities: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Return the pairs of cities joined by the Euclidean minimum spanning tree."""
    n = len(cities)
    full = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=2)
    tree = minimum_spanning_tree(full).tocoo()
    return sorted((min(int(i), int(j)), max(int(i), int(j))) for i, j in zip(tree.row, tree.col, strict=True)
                  if i < n and j < n)


def delaunay_pairs(cities: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Return the pairs of cities joined by the Delaunay triangulation, the most connected planar network."""
    pairs: set[tuple[int, int]] = set()
    for a, b, c in Delaunay(cities).simplices:
        for i, j in ((a, b), (b, c), (a, c)):
            pairs.add((min(int(i), int(j)), max(int(i), int(j))))
    return sorted(pairs)


@dataclass(frozen=True)
class Scores:
    """
    A network's three measures, against the MST of the same cities.

    Attributes
    ----------
    tl_mst : float
        Total length as a multiple of the MST's.
    md_mst : float
        Mean city-to-city distance as a multiple of the MST's.
    ft : float
        Chance that the cities stay connected after one random link fails.
    """

    tl_mst: float
    md_mst: float
    ft: float


def score(network: Network, cities: NDArray[np.float64]) -> Scores:
    """
    Score a network against the MST of the cities.

    Parameters
    ----------
    network : Network
        The network; its cities must be the given cities, in order.
    cities : array of float
        The cities' positions.
    """
    mst = city_network(cities, mst_pairs(cities))
    return Scores(network.total_length() / mst.total_length(),
                  network.mean_city_distance() / mst.mean_city_distance(),
                  network.fault_tolerance())


def onto_cities(points: NDArray[np.float64], cities: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Return a drawn network's points placed on the standard city positions.

    A panel of the paper's figure draws the same cities at slightly different places. Its first
    ``len(cities)`` points are its cities in the standard order: they are moved to the standard positions, and
    its junctions are moved by the affine map that best carries its cities onto the standard ones, so every
    line still ends on its city.
    """
    k = len(cities)
    own = np.column_stack([points[:k], np.ones(k)])
    affine, *_ = np.linalg.lstsq(own, cities, rcond=None)
    out: NDArray[np.float64] = np.column_stack([points, np.ones(len(points))]) @ affine
    out[:k] = cities
    return out

