from __future__ import annotations

import numpy as np

from motion_analytics_toolkit.simulate import (
    SyntheticTrajectory,
    simulate_2d_trajectory,
)


def test_simulate_2d_trajectory_structure_bounds_and_reproducibility():
    t1 = simulate_2d_trajectory(
        duration=60.0,
        fs=20.0,
        bounds=(0.0, 100.0, 0.0, 100.0),
        n_bouts=3,
        n_artifacts=2,
        dropout_rate=0.02,
        seed=42,
    )
    t2 = simulate_2d_trajectory(
        duration=60.0,
        fs=20.0,
        bounds=(0.0, 100.0, 0.0, 100.0),
        n_bouts=3,
        n_artifacts=2,
        dropout_rate=0.02,
        seed=42,
    )

    assert isinstance(t1, SyntheticTrajectory)
    assert t1.x.shape == (1200,)
    assert t1.y.shape == (1200,)
    assert t1.time.shape == (1200,)
    assert len(t1.bout_intervals) == 3
    assert len(t1.artifact_indices) == 2
    assert np.isnan(t1.x).any()
    assert np.allclose(t1.x, t2.x, equal_nan=True)
    assert np.allclose(t1.y, t2.y, equal_nan=True)
