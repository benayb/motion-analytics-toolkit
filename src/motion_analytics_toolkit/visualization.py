"""Visualizations for 2D trajectories, spatial density, and activity bouts."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from .zones import occupancy_density


def plot_trajectory_and_density(
    x: np.ndarray,
    y: np.ndarray,
    speed: np.ndarray | None = None,
    rect_zones: dict[str, tuple[float, float, float, float]] | None = None,
    polygons: dict[str, np.ndarray] | None = None,
    grid_size: int = 60,
    title: str = "Spatial Trajectory & Occupancy Density",
    save_path: str | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Plot a 2-panel spatial summary: trajectory path (left) & KDE occupancy heatmap (right)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    fig, (ax_traj, ax_kde) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)

    # Left panel: 2D trajectory (colored by speed if supplied)
    if speed is not None:
        sc = ax_traj.scatter(x, y, c=speed, cmap="viridis", s=10, alpha=0.85, zorder=3)
        ax_traj.plot(x, y, color="#94a3b8", linewidth=0.7, alpha=0.45, zorder=2)
        fig.colorbar(sc, ax=ax_traj, label="Speed (units/s)", shrink=0.82)
    else:
        ax_traj.plot(x, y, color="#1d4ed8", linewidth=1.1, alpha=0.8, zorder=3)

    ax_traj.scatter([x[0]], [y[0]], color="#16a34a", s=55, label="Start", zorder=4)
    ax_traj.scatter([x[-1]], [y[-1]], color="#dc2626", s=55, marker="X", label="End", zorder=4)

    # Optional rectangular or polygonal zone overlays
    if rect_zones:
        for name, (xmin, xmax, ymin, ymax) in rect_zones.items():
            rect = Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                fill=False, edgecolor="#334155", linestyle="--", linewidth=1.1, zorder=1
            )
            ax_traj.add_patch(rect)
            ax_traj.text(xmin + 0.02 * (xmax - xmin), ymax - 0.06 * (ymax - ymin), name, fontsize=8, color="#334155")

    if polygons:
        for name, poly in polygons.items():
            patch = Polygon(poly, closed=True, fill=False, edgecolor="#334155", linestyle="--", linewidth=1.1, zorder=1)
            ax_traj.add_patch(patch)

    ax_traj.set_title("2D Trajectory Path", fontweight="bold")
    ax_traj.set_xlabel("X position")
    ax_traj.set_ylabel("Y position")
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.legend(frameon=False, loc="upper right", fontsize=8)

    # Right panel: Gaussian KDE occupancy density
    xi, yi, zi = occupancy_density(x, y, grid_size=grid_size)
    im = ax_kde.pcolormesh(xi, yi, zi, shading="auto", cmap="magma")
    ax_kde.plot(x, y, color="white", linewidth=0.5, alpha=0.3)
    fig.colorbar(im, ax=ax_kde, label="Occupancy Density", shrink=0.82)
    ax_kde.set_title("Smoothed Occupancy Heatmap", fontweight="bold")
    ax_kde.set_xlabel("X position")
    ax_kde.set_ylabel("Y position")
    ax_kde.set_aspect("equal", adjustable="box")

    fig.suptitle(title, fontsize=12, fontweight="bold")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, (ax_traj, ax_kde)


def plot_speed_and_bouts(
    time: np.ndarray,
    speed: np.ndarray,
    segments: list[tuple[int, int]],
    threshold: float | None = None,
    title: str = "Instantaneous Speed & Detected Activity Bouts",
    save_path: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a 1D speed trace with threshold line and shaded active-movement segments."""
    time = np.asarray(time, dtype=float)
    speed = np.asarray(speed, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 3.0), constrained_layout=True)
    ax.plot(time, speed, color="#1f2937", linewidth=1.1, label="Speed")

    if threshold is not None:
        ax.axhline(threshold, color="#dc2626", linestyle="--", linewidth=1.1, label=f"Threshold ({threshold})")

    for i, (start, end) in enumerate(segments):
        t0 = time[start]
        t1 = time[min(end - 1, len(time) - 1)]
        ax.axvspan(t0, t1, color="#f59e0b", alpha=0.28, label="Active bout" if i == 0 else None)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (units/s)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax