"""
Unit tests for placing the paper's drawing on the map (no files).
"""

import numpy as np
import pytest

from slime_mould.geo import ANCHORS, fit, plane

pytestmark = pytest.mark.unit


def drawing_from(matrix: np.ndarray) -> np.ndarray:
    """Make 33 drawing positions whose anchors map exactly onto their real places under ``matrix``."""
    positions = np.zeros((33, 2))
    inverse = np.linalg.inv(matrix[:2])
    for i, (_, lat, lon) in ANCHORS.items():
        positions[i] = (np.array([lon, lat]) - matrix[2]) @ inverse
    return positions


class TestGeoFit:
    """Test suite for the affine fit to recognised cities."""

    def test_exact_drawing_fits_with_no_misses(self) -> None:
        """A drawing made from a known map is fitted back with every anchor on its place."""
        known = np.array([[0.02, 0.001], [0.0005, -0.016], [129.6, 45.4]])
        assert max(fit(drawing_from(known)).misses_km.values()) < 1e-6

    def test_fit_recovers_the_map(self) -> None:
        """The fitted map carries the drawing's Tokyo onto Tokyo's real place."""
        known = np.array([[0.02, 0.001], [0.0005, -0.016], [129.6, 45.4]])
        lonlat = fit(drawing_from(known)).lonlat(drawing_from(known)[[15]])
        assert lonlat[0] == pytest.approx([139.767, 35.681])

    def test_plane_shrinks_longitude(self) -> None:
        """One degree of longitude near Tokyo is drawn about 0.81 of a degree of latitude."""
        assert plane(np.array([[1.0, 0.0]]))[0, 0] == pytest.approx(np.cos(np.radians(35.7)))
