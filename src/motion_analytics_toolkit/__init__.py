"""motion_analytics_toolkit

Generic building blocks for analyzing 2D motion and spatial position
of any tracked object — a vehicle, a sports player, a robot, a
drone:

- kinematics: turn (x, y, t) tracking data into speed and distance,
              with artifact removal for implausible tracking jumps
- events:     detect activity segments in a 1D signal via threshold +
              duration criteria (e.g. fast-movement segments from a
              speed trace)
- zones:      classify (x, y) points into spatial regions of a
              tracked space (rectangular grids or annulus sectors),
              with optional rotation; or build a smoothed occupancy
              density heatmap independent of any zone definition

Every function takes plain numpy arrays / floats — no file formats,
no domain-specific parameters baked in.
"""

__version__ = "0.2.0"

from .kinematics import speed_from_positions, cumulative_distance, remove_speed_artifacts
from .events import detect_active_segments, find_threshold_crossing
from .zones import (
    classify_rectangular_zones,
    generate_annulus_sector,
    rotate_points,
    point_in_polygon,
    occupancy_density,
)

__all__ = [
    "speed_from_positions",
    "cumulative_distance",
    "remove_speed_artifacts",
    "detect_active_segments",
    "find_threshold_crossing",
    "classify_rectangular_zones",
    "generate_annulus_sector",
    "rotate_points",
    "point_in_polygon",
    "occupancy_density",
]
