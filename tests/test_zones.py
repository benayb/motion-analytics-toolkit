import math

import numpy as np
import pytest

from motion_analytics_toolkit import (
    classify_rectangular_zones,
    generate_annulus_sector,
    point_in_polygon,
    rotate_points,
    occupancy_density,
)


def test_point_in_polygon_square():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    x = np.array([5, 15, -1, 5])
    y = np.array([5, 5, 5, 15])

    result = point_in_polygon(x, y, square)
    assert list(result) == [True, False, False, False]


def test_rotate_points_90_degrees():
    x, y = rotate_points(np.array([1.0]), np.array([0.0]), angle_deg=90)
    assert x[0] == pytest.approx(0.0, abs=1e-9)
    assert y[0] == pytest.approx(1.0, abs=1e-9)


def test_rotate_points_around_nonzero_center_is_identity_at_center():
    x, y = rotate_points(np.array([3.0]), np.array([3.0]), angle_deg=45, center=(3.0, 3.0))
    assert x[0] == pytest.approx(3.0)
    assert y[0] == pytest.approx(3.0)


def test_annulus_sector_membership():
    sector = generate_annulus_sector(0, 90, outer_radius=2, inner_radius=1, n_points=50)

    # inside the ring, within the angular range
    px = 1.5 * math.cos(math.radians(45))
    py = 1.5 * math.sin(math.radians(45))
    assert point_in_polygon(np.array([px]), np.array([py]), sector)[0]

    # inside the inner hole (too close to center)
    px2 = 0.5 * math.cos(math.radians(45))
    py2 = 0.5 * math.sin(math.radians(45))
    assert not point_in_polygon(np.array([px2]), np.array([py2]), sector)[0]

    # beyond the outer radius
    px3 = 3.0 * math.cos(math.radians(45))
    py3 = 3.0 * math.sin(math.radians(45))
    assert not point_in_polygon(np.array([px3]), np.array([py3]), sector)[0]


def test_classify_rectangular_zones_basic():
    zones = {
        "center": (4, 6, 4, 6),
        "space": (0, 10, 0, 10),
    }
    x = np.array([5, 1, 20])
    y = np.array([5, 1, 20])

    labels = classify_rectangular_zones(x, y, zones)
    assert list(labels) == ["center", "space", None]


def test_classify_rectangular_zones_order_matters():
    # Same two overlapping zones, but "space" listed first now "wins"
    zones = {
        "space": (0, 10, 0, 10),
        "center": (4, 6, 4, 6),
    }
    x = np.array([5.0])
    y = np.array([5.0])
    labels = classify_rectangular_zones(x, y, zones)
    assert labels[0] == "space"


def test_occupancy_density_shape_and_positivity():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    y = rng.normal(0, 1, 300)

    xi, yi, zi = occupancy_density(x, y, grid_size=15)
    assert xi.shape == (15, 15)
    assert yi.shape == (15, 15)
    assert zi.shape == (15, 15)
    assert np.all(zi >= 0)
    assert zi.sum() > 0


def test_occupancy_density_peaks_near_cluster_center():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 0.5, 500)
    y = rng.normal(-5, 0.5, 500)

    xi, yi, zi = occupancy_density(x, y, grid_size=30)
    peak_idx = np.unravel_index(np.argmax(zi), zi.shape)
    peak_x, peak_y = xi[peak_idx], yi[peak_idx]

    assert abs(peak_x - 10) < 1.5
    assert abs(peak_y - (-5)) < 1.5


def test_occupancy_density_drops_nan_points():
    x = np.array([0.0, 1.0, np.nan, 2.0, 0.5])
    y = np.array([0.0, 2.0, 5.0, 0.5, 3.0])
    xi, yi, zi = occupancy_density(x, y, grid_size=10)
    assert zi.shape == (10, 10)  # doesn't error, just excludes the NaN point


def test_occupancy_density_requires_min_points():
    with pytest.raises(ValueError):
        occupancy_density(np.array([1.0]), np.array([1.0]))
