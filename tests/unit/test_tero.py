"""
Unit tests for the slime mould's rule (no files, no server).
"""

import numpy as np
import pytest

from slime_mould.mesh import random_mesh
from slime_mould.tero import TeroNetwork, TeroParams, adapt

pytestmark = pytest.mark.unit

#: A square of four nodes with one diagonal: 0-1-2-3-0 and 0-2.
SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
SQUARE_EDGES = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]])


def square(params: TeroParams | None = None) -> TeroNetwork:
    """The square with food at nodes 0 and 2, equal weights."""
    return TeroNetwork(SQUARE, SQUARE_EDGES, [0, 2], [1.0, 1.0], params or TeroParams(1.8, 1.0),
                       np.random.default_rng(0))


class TestFlow:
    """Test suite for the flow through the tubes."""

    def test_flow_is_conserved(self) -> None:
        """What the source pushes in, the sink draws out: I0 leaves node 0 in total."""
        net = square(TeroParams(1.8, 2.5))
        q = net.flux(0, 2)
        out_of_source = sum(q[k] if a == 0 else -q[k] for k, (a, b) in enumerate(SQUARE_EDGES) if 0 in (a, b))
        assert out_of_source == pytest.approx(2.5)

    def test_flow_prefers_the_shorter_route(self) -> None:
        """With equal conductivities, the diagonal (length 1.41) carries more than either two-sided route."""
        net = square()
        net.conductivity[:] = 1.0
        q = np.abs(net.flux(0, 2))
        assert q[4] > q[0]

    def test_source_and_sink_differ(self) -> None:
        """A drawn pair is always two different food sources."""
        net = square()
        assert all(len(set(net.draw_pair())) == 2 for _ in range(200))


class TestAdaptation:
    """Test suite for how tubes thicken and thin."""

    def test_tube_settles_at_its_response(self) -> None:
        """Held at a fixed flow Q, a tube settles at f(Q) = Q^gamma / (1 + Q^gamma): 0.5 at Q = 1."""
        d = np.array([0.9])
        for _ in range(500):
            d = adapt(d, np.array([1.0]), TeroParams(1.8, 1.0, dt=0.1))
        assert d[0] == pytest.approx(0.5, abs=1e-6)

    def test_unused_tube_fades(self) -> None:
        """With no flow, a tube thins by a factor 1 / (1 + dt) each step."""
        d = adapt(np.array([1.0]), np.array([0.0]), TeroParams(1.8, 1.0, dt=0.25))
        assert d[0] == pytest.approx(0.8)

    def test_expected_response_matches_the_only_pair(self) -> None:
        """With two food sources there is one pair, so the expected response is f(|Q|) for that pair."""
        net = square()
        q = np.abs(net.flux(0, 2)) ** 1.8
        assert net.expected_response() == pytest.approx(q / (1 + q))


class TestSurvivingNetwork:
    """Test suite for reading the network that survives."""

    def test_dead_end_is_trimmed(self) -> None:
        """A spur to a node with no food is dropped even if its tube is thick."""
        points = np.vstack([SQUARE, [[2.0, 0.0]]])
        edges = np.vstack([SQUARE_EDGES, [[1, 4]]])
        net = TeroNetwork(points, edges, [0, 2], [1.0, 1.0], TeroParams(1.8, 1.0), np.random.default_rng(0))
        net.average[:] = 1.0
        assert all(4 not in (a, b) for a, b, _ in net.network(1e-3, 2).links)

    def test_chain_becomes_one_link(self) -> None:
        """With only the 0-1-2 route alive, the two food sources are joined by one link of length 2."""
        net = square()
        net.average[:] = 0.0
        net.average[[0, 1]] = 1.0
        links = net.network(1e-3, 2).links
        assert [(a, b, round(length, 6)) for a, b, length in links] == [(0, 1, 2.0)]

    def test_mesh_keeps_the_cities_first(self) -> None:
        """The mesh's first points are the cities, unchanged, and the extra points lie inside their hull."""
        cities = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        points, _ = random_mesh(cities, 40, np.random.default_rng(3))
        inside = (points[3:, 0] >= 0) & (points[3:, 1] >= 0) & (points[3:].sum(axis=1) <= 10)
        assert (np.array_equal(points[:3], cities), bool(inside.all()), len(points)) == (True, True, 43)
