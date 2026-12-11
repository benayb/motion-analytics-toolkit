"""Trajectory geometry, smoothing, and spatial dwell-time summaries."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth_trajectory(
    x: np.ndarray,
    y: np.ndarray,
    sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 2D tracking coordinates with a 1D Gaussian kernel while preserving NaNs.

    Uses normalized convolution so brief tracking dropouts (NaNs) do not bleed
    into neighboring valid samples.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if sigma <= 0:
        return x.copy(), y.copy()

    def _nan_gaussian(arr: np.ndarray) -> np.ndarray:
        valid = ~np.isnan(arr)
        filled = np.where(valid, arr, 0.0)
        weights = gaussian_filter1d(valid.astype(float), sigma=sigma, mode="nearest")
        smoothed = gaussian_filter1d(filled, sigma=sigma, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            out = smoothed / weights
        out[~valid] = np.nan
        return out

    return _nan_gaussian(x), _nan_gaussian(y)


def heading_and_turn_angles(
    x: np.ndarray,
    y: np.ndarray,
    degrees: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute step-by-step heading and signed turning angles along a 2D trajectory.

    Returns
    -------
    heading : np.ndarray
        Direction of each displacement vector in ``[-180, 180]`` deg (or radians),
        with index 0 set to NaN.
    turn_angle : np.ndarray
        Change in heading between consecutive steps wrapped to ``[-180, 180]`` deg,
        with indices 0 and 1 set to NaN.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")

    dx = np.diff(x)
    dy = np.diff(y)
    step_heading = np.arctan2(dy, dx)
    heading = np.concatenate([[np.nan], step_heading])

    dtheta = np.diff(step_heading)
    dtheta = (dtheta + np.pi) % (2 * np.pi) - np.pi
    turn_angle = np.concatenate([[np.nan, np.nan], dtheta])

    if degrees:
        heading = np.degrees(heading)
        turn_angle = np.degrees(turn_angle)

    return heading, turn_angle


def straightness_index(x: np.ndarray, y: np.ndarray) -> float:
    """Compute trajectory straightness (net displacement / total path length) in ``[0, 1]``.

    Values near 1.0 indicate direct, ballistic travel; values near 0.0 indicate
    tortuous or meandering exploration.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[valid], y[valid]
    if len(xv) < 2:
        return float("nan")

    net_disp = float(np.hypot(xv[-1] - xv[0], yv[-1] - yv[0]))
    path_len = float(np.sum(np.hypot(np.diff(xv), np.diff(yv))))
    if path_len == 0.0:
        return 0.0
    return net_disp / path_len


def zone_dwell_summary(
    zone_labels: np.ndarray,
    dt: float = 1.0,
) -> dict[str, dict[str, float | int]]:
    """Summarize total time, fraction of time, and entry count per spatial zone.

    Parameters
    ----------
    zone_labels : np.ndarray
        1D object/string array of per-sample zone names (with ``None`` for unzoned).
    dt : float, default=1.0
        Sampling interval in seconds per frame.
    """
    labels = np.asarray(zone_labels, dtype=object)
    total_samples = len(labels)
    unique_zones = sorted({z for z in labels if z is not None})

    summary: dict[str, dict[str, float | int]] = {}
    for zone in unique_zones:
        in_zone = labels == zone
        entries = int(np.sum((~in_zone[:-1]) & in_zone[1:]) + (1 if in_zone[0] else 0))
        samples = int(np.sum(in_zone))
        summary[str(zone)] = {
            "samples": samples,
            "duration_s": round(samples * dt, 4),
            "fraction": round(samples / max(total_samples, 1), 4),
            "entries": entries,
        }
    return summary