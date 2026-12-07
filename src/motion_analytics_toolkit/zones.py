"""Spatial zone identification for a tracked 2D space.

Turns raw (x, y) tracking points into zone labels — "was the object
in region A, B, or C" — for two common region shapes: rectangular
grids (e.g. a floor plan, a court, a geofenced area) and annulus
sectors (ring-shaped wedges, e.g. a section of a circular track or a
radar sweep). Geometry helpers (rotation, point-in-polygon) are
generic and reusable beyond either shape.
"""

from __future__ import annotations

import numpy as np


def rotate_points(
    x: np.ndarray, y: np.ndarray, angle_deg: float, center: tuple[float, float] = (0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate points by ``angle_deg`` (counterclockwise) around ``center``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    cx, cy = center
    theta = np.radians(angle_deg)
    xs, ys = x - cx, y - cy
    x_rot = xs * np.cos(theta) - ys * np.sin(theta) + cx
    y_rot = xs * np.sin(theta) + ys * np.cos(theta) + cy
    return x_rot, y_rot


def generate_annulus_sector(
    start_angle: float,
    end_angle: float,
    outer_radius: float,
    inner_radius: float,
    center: tuple[float, float] = (0.0, 0.0),
    n_points: int = 50,
) -> np.ndarray:
    """Build the polygon outline of a ring sector (a wedge-shaped
    region between two radii and two angles, e.g. one section of a
    circular track or a lane in a radar/sonar sweep), as an
    ``(N, 2)`` array of (x, y) vertices suitable for
    ``point_in_polygon``.

    Angles are in degrees, measured counterclockwise from the positive
    x-axis.
    """
    angles = np.radians(np.linspace(start_angle, end_angle, n_points))
    cx, cy = center

    outer = np.stack(
        [cx + outer_radius * np.cos(angles), cy + outer_radius * np.sin(angles)], axis=1
    )
    inner = np.stack(
        [cx + inner_radius * np.cos(angles[::-1]), cy + inner_radius * np.sin(angles[::-1])], axis=1
    )
    return np.concatenate([outer, inner], axis=0)


def point_in_polygon(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized point-in-polygon test (ray casting).

    Parameters
    ----------
    x, y:
        1D arrays of query points.
    polygon:
        ``(N, 2)`` array of polygon vertices, in order (as produced by
        ``generate_annulus_sector``).

    Returns
    -------
    Boolean array, ``True`` where the point falls inside the polygon.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    poly_x = polygon[:, 0]
    poly_y = polygon[:, 1]
    n = len(polygon)

    inside = np.zeros(x.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]

        intersects = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi
        )
        inside ^= intersects
        j = i

    return inside


def classify_rectangular_zones(
    x: np.ndarray, y: np.ndarray, zones: dict[str, tuple[float, float, float, float]]
) -> np.ndarray:
    """Classify each (x, y) point into one of several rectangular zones.

    Parameters
    ----------
    x, y:
        1D arrays of query points.
    zones:
        Mapping of zone name -> ``(xmin, xmax, ymin, ymax)``. Checked
        in insertion order; a point matching more than one zone gets
        the first match, so put more specific (e.g. smaller, nested)
        zones first.

    Returns
    -------
    Object array of zone-name strings, same length as ``x``, with
    ``None`` where a point falls in none of the given zones.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    labels = np.full(x.shape, None, dtype=object)

    for name, (xmin, xmax, ymin, ymax) in zones.items():
        unassigned = labels == None  # noqa: E711
        in_zone = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        labels[unassigned & in_zone] = name

    return labels


def occupancy_density(
    x: np.ndarray,
    y: np.ndarray,
    grid_size: int = 50,
    padding: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothed 2D occupancy heatmap from a cloud of tracked points.

    A Gaussian kernel density estimate over ``(x, y)`` — how much time
    (or how many samples) was spent near each location, smoothed
    rather than binned into a coarse grid. Useful for visualizing
    where a tracked object spent its time, independent of any
    specific zone definition.

    Parameters
    ----------
    x, y:
        1D arrays of point coordinates. NaNs are dropped before
        estimation.
    grid_size:
        Number of grid points along each axis of the output.
    padding:
        Fraction of the data's coordinate range to pad the grid by on
        each side, so density near the edge of the observed range
        isn't cut off. E.g. ``0.1`` adds 10% of the x-range as margin
        on both the left and right.

    Returns
    -------
    ``(xi, yi, zi)``: 2D coordinate grids (as from ``np.mgrid``) and
    the estimated density at each grid point, all shape
    ``(grid_size, grid_size)``.
    """
    from scipy.stats import gaussian_kde

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~(np.isnan(x) | np.isnan(y))
    x, y = x[valid], y[valid]

    if len(x) < 2:
        raise ValueError("need at least 2 valid (x, y) points to estimate a density")

    x_range = x.max() - x.min() or 1.0
    y_range = y.max() - y.min() or 1.0
    x_pad = x_range * padding
    y_pad = y_range * padding

    kde = gaussian_kde(np.vstack([x, y]))
    xi, yi = np.mgrid[
        x.min() - x_pad : x.max() + x_pad : complex(0, grid_size),
        y.min() - y_pad : y.max() + y_pad : complex(0, grid_size),
    ]
    zi = kde(np.vstack([xi.ravel(), yi.ravel()])).reshape(xi.shape)

    return xi, yi, zi
