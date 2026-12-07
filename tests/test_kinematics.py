import numpy as np
import pytest

from motion_analytics_toolkit import speed_from_positions, cumulative_distance, remove_speed_artifacts


def test_speed_constant_velocity():
    # Moves 1 unit per sample along x, sampled every 0.5s -> speed = 2 units/s
    x = np.arange(10, dtype=float)
    y = np.zeros(10)
    speed = speed_from_positions(x, y, timestamps=0.5)

    assert np.isnan(speed[0])
    assert np.allclose(speed[1:], 2.0)


def test_speed_with_timestamp_array():
    x = np.array([0.0, 1.0, 3.0, 6.0])
    y = np.zeros(4)
    t = np.array([0.0, 1.0, 2.0, 3.0])  # dt = 1 each

    speed = speed_from_positions(x, y, timestamps=t)
    assert np.allclose(speed[1:], [1.0, 2.0, 3.0])


def test_speed_units_per_pixel_scales_linearly():
    x = np.arange(5, dtype=float)
    y = np.zeros(5)
    speed_px = speed_from_positions(x, y, timestamps=1.0)
    speed_cm = speed_from_positions(x, y, timestamps=1.0, units_per_pixel=0.1)

    assert np.allclose(speed_cm[1:], speed_px[1:] * 0.1)


def test_speed_mismatched_shapes_raises():
    with pytest.raises(ValueError):
        speed_from_positions(np.zeros(5), np.zeros(4), timestamps=1.0)


def test_speed_propagates_nan():
    x = np.array([0.0, 1.0, np.nan, 3.0])
    y = np.zeros(4)
    speed = speed_from_positions(x, y, timestamps=1.0)
    assert np.isnan(speed[2])
    assert np.isnan(speed[3])


def test_cumulative_distance_straight_line():
    x = np.arange(5, dtype=float)
    y = np.zeros(5)
    dist = cumulative_distance(x, y)
    assert np.allclose(dist, [0, 1, 2, 3, 4])


def test_cumulative_distance_skips_nan_gaps():
    x = np.array([0.0, 1.0, np.nan, 3.0])
    y = np.zeros(4)
    dist = cumulative_distance(x, y)
    # NaN step contributes 0 rather than propagating NaN forward
    assert not np.isnan(dist[-1])
    assert dist[-1] >= dist[1]


def test_remove_speed_artifacts_flags_spike():
    speed = np.array([1.0, 1.1, 1.2, 50.0, 1.3, 1.4])
    cleaned = remove_speed_artifacts(speed, threshold=10.0)

    assert np.isnan(cleaned[3])  # the spike itself
    assert not np.isnan(cleaned[0])
    assert cleaned[0] == 1.0


def test_remove_speed_artifacts_no_false_positives_on_smooth_signal():
    speed = np.linspace(0, 5, 50)  # smooth ramp, no jumps
    cleaned = remove_speed_artifacts(speed, threshold=1.0)
    assert not np.any(np.isnan(cleaned))
    assert np.allclose(cleaned, speed)


def test_remove_speed_artifacts_does_not_mutate_input():
    speed = np.array([1.0, 100.0, 1.0])
    original = speed.copy()
    remove_speed_artifacts(speed, threshold=5.0)
    assert np.array_equal(speed, original)
