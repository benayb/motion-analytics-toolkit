"""Threshold-and-duration event detection on a 1D signal.

A common pattern in signal analysis: given some time series (a speed
trace, a sensor reading), find contiguous stretches where
it's above a threshold for at least some minimum duration — an
"activity segment" detector. Applies to any 1D signal.
"""

from __future__ import annotations

import numpy as np


def find_threshold_crossing(signal: np.ndarray, threshold: float, direction: str = "rising") -> np.ndarray:
    """Indices where ``signal`` crosses ``threshold``.

    Parameters
    ----------
    signal:
        1D array.
    threshold:
        Value to detect crossings of.
    direction:
        ``"rising"`` (below -> above), ``"falling"`` (above -> below),
        or ``"both"``.

    Returns
    -------
    Integer array of indices *after* each crossing (i.e. the first
    sample already on the new side of the threshold).
    """
    signal = np.asarray(signal, dtype=float)
    above = signal > threshold

    rising = np.flatnonzero(~above[:-1] & above[1:]) + 1
    falling = np.flatnonzero(above[:-1] & ~above[1:]) + 1

    if direction == "rising":
        return rising
    elif direction == "falling":
        return falling
    elif direction == "both":
        return np.sort(np.concatenate([rising, falling]))
    else:
        raise ValueError("direction must be 'rising', 'falling', or 'both'")


def detect_active_segments(
    signal: np.ndarray,
    threshold: float,
    min_duration: int,
    merge_gap: int = 0,
) -> list[tuple[int, int]]:
    """Find contiguous above-threshold segments of at least ``min_duration`` samples.

    Parameters
    ----------
    signal:
        1D array (e.g. a speed trace). NaNs are treated as below
        threshold.
    threshold:
        A sample counts as "active" when ``signal > threshold``.
    min_duration:
        Minimum segment length, in samples, to be kept.
    merge_gap:
        If > 0, gaps between consecutive above-threshold stretches
        shorter than this many samples are bridged into a single segment
        before the duration filter is applied — useful for ignoring
        brief threshold dips within an otherwise continuous segment.

    Returns
    -------
    List of ``(start_index, end_index)`` tuples, ``end_index``
    exclusive, in signal order.
    """
    signal = np.asarray(signal, dtype=float)
    above = np.nan_to_num(signal, nan=-np.inf) > threshold

    # Raw runs of True
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for i, val in enumerate(above):
        if val and not in_run:
            in_run = True
            start = i
        elif not val and in_run:
            in_run = False
            runs.append((start, i))
    if in_run:
        runs.append((start, len(above)))

    if not runs:
        return []

    # Bridge short gaps between runs
    if merge_gap > 0:
        merged = [runs[0]]
        for s, e in runs[1:]:
            prev_s, prev_e = merged[-1]
            if s - prev_e <= merge_gap:
                merged[-1] = (prev_s, e)
            else:
                merged.append((s, e))
        runs = merged

    return [(s, e) for s, e in runs if (e - s) >= min_duration]
