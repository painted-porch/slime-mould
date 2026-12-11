"""
Unit tests for keeping tubes off water (no files).
"""

import numpy as np
import pytest

from slime_mould.geo import GeoFit, Land

pytestmark = pytest.mark.unit

#: The drawing is the map itself: x is longitude, y is latitude.
IDENTITY = GeoFit(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), {})
#: A U-shaped island around a bay: land everywhere in the 10 by 10 square except the bay x 4-6, y 3-10.
RING = np.array([[0, 0], [10, 0], [10, 10], [6, 10], [6, 3], [4, 3], [4, 10], [0, 10], [0, 0]], dtype=float)
CITIES = np.array([[2.0, 8.0], [8.0, 8.0], [5.0, 1.0]])


def land() -> Land:
    """The island, with a tiny margin around its cities."""
    return Land(RING, IDENTITY, CITIES, city_margin_km=0.01)


class TestLand:
    """Test suite for the land test."""

    def test_points_in_the_bay_are_water(self) -> None:
        """A point in the bay is not land; points on either shore are."""
        assert land().on_land(np.array([[5.0, 6.0], [2.0, 6.0], [8.0, 6.0]])).tolist() == [False, True, True]

    def test_tube_across_the_bay_is_refused(self) -> None:
        """The straight tube between the two northern cities crosses the bay."""
        assert land().link_on_land(CITIES[0], CITIES[1]) is False

    def test_tube_round_the_bay_is_kept(self) -> None:
        """A tube from a northern city down to the southern one stays on land."""
        assert land().link_on_land(CITIES[0], np.array([2.0, 1.0])) is True

    def test_a_city_counts_as_land_even_in_the_water(self) -> None:
        """A city whose fitted position falls just offshore is still land, within the margin."""
        wet = Land(RING, IDENTITY, np.array([[5.0, 5.0]]), city_margin_km=50.0)
        assert bool(wet.on_land(np.array([[5.0, 5.0]]))[0]) is True
