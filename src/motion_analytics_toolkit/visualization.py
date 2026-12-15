"""Visualizations for 2D trajectories, spatial density, and activity bouts."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from .zones import occupancy_density


def _theme_colors(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "text": "#f8fafc",
            "muted": "#94a3b8",
            "spine": "#475569",
            "zone": "#94a3b8",
            "traj": "#38bdf8",
            "speed": "#f8fafc",
            "thresh": "#f87171",
            "bout": "#fbbf24",
        }
    return {
        "text": "#0f172a",
        "muted": "#475569",
        "spine": "#cbd5e1",
        "zone": "#334155",
        "traj": "#1d4ed8",
        "speed": "#1f2937",
        "thresh": "#dc2626",
        "bout": "#f59e0b",
    }


def _apply_transparent_theme(fig: plt.Figure, axes: list[plt.Axes], colors: dict[str, str]) -> None:
    fig.patch.set_facecolor("none")
    for ax in axes:
        ax.set_facecolor("none")
        ax.tick_params(colors=colors["muted"])
        for side, spine in ax.spines.items():
            if spine.get_visible():
                spine.set_color(colors["spine"])


def plot_trajectory_and_density(
    x: np.ndarray,
    y: np.ndarray,
    speed: np.ndarray | None = None,
    rect_zones: dict[str, tuple[float, float, float, float]] | None = None,
    polygons: dict[str, np.ndarray] | None = None,
    grid_size: int = 60,
    title: str = "Spatial Trajectory & Occupancy Density",
    save_path: str | None = None,
    dark_mode: bool = True,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Plot a 2-panel spatial summary: trajectory path (left) & KDE occupancy heatmap (right)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    colors = _theme_colors(dark_mode)

    fig, (ax_traj, ax_kde) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)

    # Left panel: 2D trajectory
    if speed is not None:
        sc = ax_traj.scatter(x, y, c=speed, cmap="viridis", s=10, alpha=0.85, zorder=3)
        ax_traj.plot(x, y, color="#94a3b8", linewidth=0.7, alpha=0.45, zorder=2)
        cbar_speed = fig.colorbar(sc, ax=ax_traj, shrink=0.82)
        cbar_speed.set_label("Speed (cm/s)", color=colors["text"])
        cbar_speed.ax.tick_params(colors=colors["muted"])
        cbar_speed.outline.set_edgecolor(colors["spine"])
    else:
        ax_traj.plot(x, y, color=colors["traj"], linewidth=1.1, alpha=0.85, zorder=3)

    ax_traj.scatter([x[0]], [y[0]], color="#22c55e", s=55, label="Start", zorder=4)
    ax_traj.scatter([x[-1]], [y[-1]], color="#ef4444", s=55, marker="X", label="End", zorder=4)

    # Optional rectangular or polygonal zone overlays
    if rect_zones:
        for name, (xmin, xmax, ymin, ymax) in rect_zones.items():
            rect = Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                fill=False, edgecolor=colors["zone"], linestyle="--", linewidth=1.1, zorder=1
            )
            ax_traj.add_patch(rect)
            ax_traj.text(
                xmin + 0.02 * (xmax - xmin),
                ymax - 0.06 * (ymax - ymin),
                name,
                fontsize=8,
                color=colors["zone"],
            )

    if polygons:
        for name, poly in polygons.items():
            patch = Polygon(
                poly, closed=True, fill=False, edgecolor=colors["zone"], linestyle="--", linewidth=1.1, zorder=1
            )
            ax_traj.add_patch(patch)

    ax_traj.set_title("2D Trajectory Path", fontweight="bold", color=colors["text"])
    ax_traj.set_xlabel("X position", color=colors["text"])
    ax_traj.set_ylabel("Y position", color=colors["text"])
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.legend(frameon=False, loc="upper right", fontsize=8, labelcolor=colors["text"])

    # Right panel: Gaussian KDE occupancy density
    xi, yi, zi = occupancy_density(x, y, grid_size=grid_size)
    im = ax_kde.pcolormesh(xi, yi, zi, shading="auto", cmap="magma")
    ax_kde.plot(x, y, color="white", linewidth=0.5, alpha=0.3)
    cbar_kde = fig.colorbar(im, ax=ax_kde, shrink=0.82)
    cbar_kde.set_label("Occupancy Density", color=colors["text"])
    cbar_kde.ax.tick_params(colors=colors["muted"])
    cbar_kde.outline.set_edgecolor(colors["spine"])

    ax_kde.set_title("Smoothed Occupancy Heatmap", fontweight="bold", color=colors["text"])
    ax_kde.set_xlabel("X position", color=colors["text"])
    ax_kde.set_ylabel("Y position", color=colors["text"])
    ax_kde.set_aspect("equal", adjustable="box")

    fig.suptitle(title, fontsize=12, fontweight="bold", color=colors["text"])
    _apply_transparent_theme(fig, fig.axes, colors)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)

    return fig, (ax_traj, ax_kde)


def plot_speed_and_bouts(
    time: np.ndarray,
    speed: np.ndarray,
    segments: list[tuple[int, int]],
    threshold: float | None = None,
    title: str = "Instantaneous Speed & Detected Activity Bouts",
    save_path: str | None = None,
    dark_mode: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a 1D speed trace with threshold line and shaded active-movement segments."""
    time = np.asarray(time, dtype=float)
    speed = np.asarray(speed, dtype=float)
    colors = _theme_colors(dark_mode)

    fig, ax = plt.subplots(figsize=(10, 3.0), constrained_layout=True)
    ax.plot(time, speed, color=colors["speed"], linewidth=1.1, label="Speed")

    if threshold is not None:
        ax.axhline(
            threshold,
            color=colors["thresh"],
            linestyle="--",
            linewidth=1.1,
            label=f"Threshold ({threshold})",
        )

    for i, (start, end) in enumerate(segments):
        t0 = time[start]
        t1 = time[min(end - 1, len(time) - 1)]
        ax.axvspan(t0, t1, color=colors["bout"], alpha=0.28, label="Active bout" if i == 0 else None)

    ax.set_title(title, fontweight="bold", color=colors["text"])
    ax.set_xlabel("Time (s)", color=colors["text"])
    ax.set_ylabel("Speed (cm/s)", color=colors["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", labelcolor=colors["text"])

    _apply_transparent_theme(fig, fig.axes, colors)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)

    return fig, ax