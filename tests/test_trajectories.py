from __future__ import annotations

import numpy as np
import pytest

from motion_analytics_toolkit.trajectories import (
    heading_and_turn_angles,
    smooth_trajectory,
    straightness_index,
    zone_dwell_summary,
)


def test_smooth_trajectory_reduces_jitter_and_preserves_nans():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 10, 100)
    x_clean, y_clean = t * 5.0, np.sin(t) * 10.0
    x_noisy = x_clean + rng.normal(0, 0.5, size=100)
    y_noisy = y_clean + rng.normal(0, 0.5, size=100)
    x_noisy[20] = np.nan
    y_noisy[20] = np.nan

    xs, ys = smooth_trajectory(x_noisy, y_noisy, sigma=1.5)
    assert np.isnan(xs[20]) and np.isnan(ys[20])
    valid = ~np.isnan(xs)
    assert np.mean((xs[valid] - x_clean[valid]) ** 2) < np.mean((x_noisy[valid] - x_clean[valid]) ** 2)

    # sigma <= 0 returns copies unchanged
    x_copy, y_copy = smooth_trajectory(x_noisy, y_noisy, sigma=0.0)
    assert np.allclose(x_copy, x_noisy, equal_nan=True)

    with pytest.raises(ValueError):
        smooth_trajectory(np.zeros(5), np.zeros(6))


def test_heading_and_turn_angles_wrapping():
    # Straight line along +x axis -> heading 0 deg, turn 0 deg
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.zeros(4)
    heading, turn = heading_and_turn_angles(x, y, degrees=True)
    assert np.isnan(heading[0])
    assert np.allclose(heading[1:], 0.0)
    assert np.isnan(turn[:2]).all()
    assert np.allclose(turn[2:], 0.0)

    # 90-degree left turn: (0,0) -> (1,0) -> (1,1)
    _, turn_90 = heading_and_turn_angles(np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]), degrees=True)
    assert turn_90[2] == pytest.approx(90.0)

    # Radians mode
    heading_rad, _ = heading_and_turn_angles(np.array([0.0, 0.0]), np.array([0.0, 1.0]), degrees=False)
    assert heading_rad[1] == pytest.approx(np.pi / 2)


def test_straightness_index():
    # Ballistic straight line -> 1.0
    assert straightness_index(np.array([0.0, 3.0, 6.0]), np.array([0.0, 4.0, 8.0])) == pytest.approx(1.0)
    # Closed loop returning to origin -> 0.0
    assert straightness_index(np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0])) == pytest.approx(0.0)
    # Stationary object -> 0.0
    assert straightness_index(np.ones(5), np.ones(5)) == 0.0
    # Fewer than 2 valid points -> NaN
    assert np.isnan(straightness_index(np.array([1.0, np.nan]), np.array([1.0, np.nan])))


def test_zone_dwell_summary():
    labels = np.array(["center", "center", "outer", None, "center", "center", "center"], dtype=object)
    summary = zone_dwell_summary(labels, dt=0.5)

    assert summary["center"]["samples"] == 5
    assert summary["center"]["duration_s"] == pytest.approx(2.5)
    assert summary["center"]["fraction"] == pytest.approx(5 / 7, rel=1e-3)
    assert summary["center"]["entries"] == 2

    assert summary["outer"]["samples"] == 1
    assert summary["outer"]["duration_s"] == pytest.approx(0.5)
    assert summary["outer"]["entries"] == 1
