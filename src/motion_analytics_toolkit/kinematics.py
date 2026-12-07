"""Speed and distance from 2D tracking data.

Turns raw (x, y) trajectories — the kind of output you get from any
object-tracking pipeline (video tracking, GPS, motion capture, manual
digitization, etc.) — into speed and distance-traveled, with an
optional unit conversion so users can work in real-world units (cm,
m...) instead of pixels.
"""

from __future__ import annotations

import numpy as np


def speed_from_positions(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray | float,
    units_per_pixel: float = 1.0,
) -> np.ndarray:
    """Instantaneous speed from a 2D trajectory.

    Parameters
    ----------
    x, y:
        1D arrays of position, same length, in pixels (or any
        consistent unit). NaNs (e.g. low-confidence tracking frames)
        propagate to the corresponding speed samples.
    timestamps:
        Either a 1D array of per-sample timestamps (seconds, same
        length as ``x``/``y``), or a single float giving a constant
        sampling interval (seconds/sample).
    units_per_pixel:
        Multiply positions by this before differencing, e.g. to
        convert pixels to centimeters using a scene's known
        pixels-per-cm calibration. Defaults to 1.0 (no conversion).

    Returns
    -------
    1D array of length ``len(x)``, with the first sample set to NaN
    (no prior sample to difference against) and speed given in
    ``units / second``.
    """
    x = np.asarray(x, dtype=float) * units_per_pixel
    y = np.asarray(y, dtype=float) * units_per_pixel

    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")

    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.hypot(dx, dy)

    if np.isscalar(timestamps) or np.ndim(timestamps) == 0:
        dt = np.full(dist.shape, float(timestamps))
    else:
        t = np.asarray(timestamps, dtype=float)
        if t.shape != x.shape:
            raise ValueError("timestamps must match x/y length when given as an array")
        dt = np.diff(t)

    with np.errstate(invalid="ignore", divide="ignore"):
        speed = dist / dt

    return np.concatenate([[np.nan], speed])


def cumulative_distance(
    x: np.ndarray,
    y: np.ndarray,
    units_per_pixel: float = 1.0,
) -> np.ndarray:
    """Running total distance traveled along a 2D trajectory.

    NaN samples are skipped (treated as zero displacement) rather than
    propagating and zeroing out the rest of the trace — this matches
    how you usually want to treat brief tracking dropouts when
    computing total distance rather than instantaneous speed.

    Returns an array the same length as ``x``, starting at 0.
    """
    x = np.asarray(x, dtype=float) * units_per_pixel
    y = np.asarray(y, dtype=float) * units_per_pixel

    dx = np.diff(x)
    dy = np.diff(y)
    step = np.hypot(dx, dy)
    step = np.nan_to_num(step, nan=0.0)

    return np.concatenate([[0.0], np.cumsum(step)])


def remove_speed_artifacts(speed: np.ndarray, threshold: float) -> np.ndarray:
    """Null out speed samples caused by a sudden tracking jump.

    Real tracking data occasionally has brief artifacts — a dropped
    marker that snaps to a wrong location for one frame — that show up
    as an implausible spike in speed followed by an equally implausible
    return. This flags any sample where the frame-to-frame *change in
    speed* exceeds ``threshold`` and replaces it with NaN, rather than
    trying to guess a corrected value.

    Parameters
    ----------
    speed:
        1D array, e.g. the output of ``speed_from_positions``.
    threshold:
        Maximum allowed |speed[i] - speed[i-1]| before a sample is
        flagged as an artifact, in the same units as ``speed``.

    Returns
    -------
    A copy of ``speed`` with flagged samples set to NaN.
    """
    speed = np.asarray(speed, dtype=float).copy()
    jumps = np.abs(np.diff(speed))
    # nan-safe: a jump computed against/into an existing NaN is not flagged
    jumps = np.nan_to_num(jumps, nan=0.0)
    artifact_idx = np.flatnonzero(jumps > threshold) + 1
    speed[artifact_idx] = np.nan
    return speed
