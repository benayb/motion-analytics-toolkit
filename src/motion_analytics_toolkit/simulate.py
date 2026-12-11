"""Synthetic 2D trajectory generator with movement bouts, dropouts, and tracking jumps."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SyntheticTrajectory:
    """Container for a simulated 2D tracking recording."""

    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    fs: float
    bout_intervals: list[tuple[int, int]]
    artifact_indices: np.ndarray


def simulate_2d_trajectory(
    duration: float = 120.0,
    fs: float = 20.0,
    bounds: tuple[float, float, float, float] = (0.0, 100.0, 0.0, 100.0),
    n_bouts: int = 5,
    n_artifacts: int = 4,
    dropout_rate: float = 0.01,
    seed: int = 0,
) -> SyntheticTrajectory:
    """Simulate a bounded 2D random-walk trajectory with fast-movement bouts and tracking noise.

    Parameters
    ----------
    duration : float, default=120.0
        Recording duration in seconds.
    fs : float, default=20.0
        Sampling frequency in Hz.
    bounds : tuple[float, float, float, float], default=(0.0, 100.0, 0.0, 100.0)
        Reflective arena boundaries ``(xmin, xmax, ymin, ymax)``.
    n_bouts : int, default=5
        Number of high-speed movement sprints injected into the trajectory.
    n_artifacts : int, default=4
        Number of single-frame tracking jump spikes injected.
    dropout_rate : float, default=0.01
        Fraction of frames set to NaN to simulate tracking dropouts.
    seed : int, default=0
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration * fs))
    dt = 1.0 / fs
    time = np.arange(n_samples) * dt
    xmin, xmax, ymin, ymax = bounds

    # Baseline correlated random walk
    speed_profile = rng.uniform(3.0, 7.0, size=n_samples)
    bout_len = int(round(3.0 * fs))
    bout_intervals: list[tuple[int, int]] = []

    candidate_starts = np.linspace(int(5 * fs), n_samples - bout_len - int(5 * fs), n_bouts, dtype=int)
    for s in candidate_starts:
        e = int(s + bout_len)
        speed_profile[s:e] = rng.uniform(22.0, 32.0)
        bout_intervals.append((int(s), e))

    # Smooth heading evolution
    angular_vel = rng.normal(0.0, 1.8, size=n_samples)
    heading = np.cumsum(angular_vel * dt)

    x = np.empty(n_samples, dtype=float)
    y = np.empty(n_samples, dtype=float)
    x[0] = 0.5 * (xmin + xmax)
    y[0] = 0.5 * (ymin + ymax)

    for i in range(1, n_samples):
        nx = x[i - 1] + speed_profile[i] * np.cos(heading[i]) * dt
        ny = y[i - 1] + speed_profile[i] * np.sin(heading[i]) * dt

        # Reflect off arena walls
        if nx < xmin:
            nx = xmin + (xmin - nx)
            heading[i:] = np.pi - heading[i:]
        elif nx > xmax:
            nx = xmax - (nx - xmax)
            heading[i:] = np.pi - heading[i:]

        if ny < ymin:
            ny = ymin + (ymin - ny)
            heading[i:] = -heading[i:]
        elif ny > ymax:
            ny = ymax - (ny - ymax)
            heading[i:] = -heading[i:]

        x[i], y[i] = nx, ny

    # Add small measurement jitter
    x += rng.normal(0.0, 0.25, size=n_samples)
    y += rng.normal(0.0, 0.25, size=n_samples)

    # Inject single-frame marker jump artifacts
    artifact_indices = np.sort(rng.choice(np.arange(10, n_samples - 10), size=n_artifacts, replace=False))
    for idx in artifact_indices:
        x[idx] += 35.0
        y[idx] -= 35.0

    # Inject brief NaN tracking dropouts (excluding artifact indices)
    dropout_mask = rng.random(n_samples) < dropout_rate
    dropout_mask[artifact_indices] = False
    x[dropout_mask] = np.nan
    y[dropout_mask] = np.nan

    return SyntheticTrajectory(
        x=x,
        y=y,
        time=time,
        fs=fs,
        bout_intervals=bout_intervals,
        artifact_indices=artifact_indices,
    )