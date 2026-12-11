"""
Unit tests for the network measures (no files, no server).
"""

import numpy as np
import pytest

from slime_mould.networks import Network, city_network, delaunay_pairs, mst_pairs, onto_cities, score

pytestmark = pytest.mark.unit

#: Four cities at the corners of a 3 by 4 rectangle.
CORNERS = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]])


def ring() -> Network:
    """The rectangle's four sides: 3 + 4 + 3 + 4 = 14 long, and any one side can fail without a split."""
    return city_network(CORNERS, [(0, 1), (1, 2), (2, 3), (0, 3)])


class TestMeasures:
    """Test suite for a network's total length, distances and fault tolerance."""

    def test_total_length_adds_the_links(self) -> None:
        """The ring is 14 long."""
        assert ring().total_length() == pytest.approx(14.0)

    def test_mst_is_the_three_shortest_sides(self) -> None:
        """The rectangle's MST is two short sides and one long side: 3 + 3 + 4 = 10."""
        assert city_network(CORNERS, mst_pairs(CORNERS)).total_length() == pytest.approx(10.0)

    def test_mean_city_distance_follows_the_links(self) -> None:
        """On the ring, the six pairs are 3, 4, 3, 4 apart along sides and 7, 7 across: mean 28 / 6."""
        assert ring().mean_city_distance() == pytest.approx(28 / 6)

    def test_ring_survives_any_single_failure(self) -> None:
        """No one side of the ring disconnects it."""
        assert ring().fault_tolerance() == pytest.approx(1.0)

    def test_tree_survives_no_failure(self) -> None:
        """Every link of a tree splits it."""
        assert city_network(CORNERS, mst_pairs(CORNERS)).fault_tolerance() == 0.0

    def test_failures_are_weighted_by_length(self) -> None:
        """A ring with a 10-long spur: the spur is the only link whose loss splits, 10 of 24 by length."""
        cities = np.vstack([CORNERS, [[13.0, 0.0]]])
        spur = city_network(cities, [(0, 1), (1, 2), (2, 3), (0, 3), (1, 4)])
        assert (spur.fault_tolerance(), spur.fault_tolerance(by_length=False)) == pytest.approx((14 / 24, 4 / 5))

    def test_junctions_count_for_length_but_not_as_cities(self) -> None:
        """Two cities joined through a junction off the straight line: the distance is the path's, 5 + 5."""
        net = Network(np.array([[0.0, 0.0], [8.0, 0.0], [4.0, 3.0]]), (0, 1), ((0, 2, 5.0), (1, 2, 5.0)))
        assert net.mean_city_distance() == pytest.approx(10.0)

    def test_disconnected_cities_have_no_mean_distance(self) -> None:
        """A network that leaves a city out cannot be measured."""
        with pytest.raises(ValueError):
            city_network(CORNERS, [(0, 1), (1, 2)]).mean_city_distance()

    def test_score_of_the_mst_is_one_one_zero(self) -> None:
        """The MST scored against itself: cost 1, efficiency 1, tolerance 0."""
        s = score(city_network(CORNERS, mst_pairs(CORNERS)), CORNERS)
        assert (s.tl_mst, s.md_mst, s.ft) == pytest.approx((1.0, 1.0, 0.0))

    def test_delaunay_of_a_rectangle_has_five_links(self) -> None:
        """Four sides and one diagonal."""
        assert len(delaunay_pairs(CORNERS)) == 5


class TestOntoCities:
    """Test suite for placing a drawn network on the standard city positions."""

    def test_cities_land_exactly_and_junctions_follow(self) -> None:
        """A panel drawn at twice the size and shifted: cities land on the standard spots, a junction maps too."""
        drawn = np.vstack([CORNERS * 2 + 5, [[8.0, 9.0]]])
        placed = onto_cities(drawn, CORNERS)
        assert np.allclose(placed, np.vstack([CORNERS, [[1.5, 2.0]]]))
