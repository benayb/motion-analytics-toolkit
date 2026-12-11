from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_analytics_toolkit.visualization import (
    plot_speed_and_bouts,
    plot_trajectory_and_density,
)
from motion_analytics_toolkit.zones import generate_annulus_sector


def test_plot_trajectory_and_density_renders_and_saves(tmp_path):
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0.5, 0.3, 60))
    y = np.cumsum(rng.normal(0.2, 0.3, 60))
    speed = np.abs(rng.normal(5.0, 1.5, 60))
    poly = generate_annulus_sector(0.0, 180.0, outer_radius=15.0, inner_radius=5.0)
    out = tmp_path / "spatial_summary.png"

    fig, (ax_traj, ax_kde) = plot_trajectory_and_density(
        x,
        y,
        speed=speed,
        rect_zones={"box": (0.0, 10.0, 0.0, 10.0)},
        polygons={"sector": poly},
        grid_size=20,
        save_path=str(out),
    )
    assert out.exists() and out.stat().st_size > 0
    plt.close(fig)

    # Also verify without speed coloring
    fig2, _ = plot_trajectory_and_density(x, y, speed=None, grid_size=20)
    plt.close(fig2)


def test_plot_speed_and_bouts_renders_and_saves(tmp_path):
    time = np.linspace(0.0, 10.0, 100)
    speed = np.ones(100) * 4.0
    speed[20:35] = 20.0
    speed[60:75] = 22.0
    out = tmp_path / "speed_bouts.png"

    fig, ax = plot_speed_and_bouts(
        time,
        speed,
        segments=[(20, 35), (60, 75)],
        threshold=12.0,
        save_path=str(out),
    )
    assert out.exists() and out.stat().st_size > 0
    plt.close(fig)
