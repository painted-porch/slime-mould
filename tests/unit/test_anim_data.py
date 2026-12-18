"""
Unit tests for the story page's map data (``site/anim_data.py``): the compact encoding, the cut-off check and the
coastline thinning.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "site"))

import anim_data


@pytest.mark.unit
class TestAnimData:
    """The helpers that turn a run's record into what the animated maps draw."""

    def test_byte_maps_zero_to_one_onto_0_to_255_and_clips(self) -> None:
        """Values become whole numbers 0..255, and anything outside 0..1 is clipped."""
        assert anim_data._byte(np.array([0.0, 0.5, 1.0, -1.0, 2.0])) == [0, 128, 255, 0, 255]

    def test_unreached_names_places_with_no_living_route_home(self) -> None:
        """A place joined only by a dead tube is unreached; places joined by living tubes are not."""
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        alive = np.array([True, True, False])
        assert anim_data._unreached(4, edges, alive, 0) == [3]

    def test_simplify_keeps_both_ends_and_drops_close_points(self) -> None:
        """Points closer than the tolerance to the last kept point go; the first and last always stay."""
        piece = np.array([[0.0, 0.0], [0.001, 0.0], [0.01, 0.0], [0.011, 0.0]])
        out = anim_data._simplify(piece, 0.005)
        assert out[0].tolist() == [0.0, 0.0] and out[-1].tolist() == [0.011, 0.0] and len(out) == 3


@pytest.mark.unit
class TestRenderWide:
    """The widescreen renderer frames each map as the page does."""

    def test_box_aspect_matches_the_page_padding(self) -> None:
        """A unit square of cities, padded as anim.js pads it, gives height over width."""
        import render_wide

        points = [[0.0, 0.0], [1.0, 1.0]]
        expected = (1.0 + 2 * 0.07) / (1.0 + 0.07 * 1.6 + 0.07)
        assert render_wide.box_aspect(points, branch=False) == pytest.approx(expected)
