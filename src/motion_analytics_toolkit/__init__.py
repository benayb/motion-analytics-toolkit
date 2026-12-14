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
- visualization: plot 2D trajectories, occupancy heatmaps, and
              1D speed traces with detected activity segments
- simulate:   generate synthetic 2D trajectories with bouts of
              fast movement, tracking artifacts, and dropouts
- trajectories: compute trajectory straightness and summarize
              time spent in spatial zones

Every function takes plain numpy arrays / floats as input and returns numpy arrays / floats as output.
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
from .visualization import plot_trajectory_and_density, plot_speed_and_bouts
from .simulate import SyntheticTrajectory, simulate_2d_trajectory
from .trajectories import (smooth_trajectory, heading_and_turn_angles, straightness_index, zone_dwell_summary)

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
    "smooth_trajectory",
    "heading_and_turn_angles",
    "plot_trajectory_and_density",
    "plot_speed_and_bouts",
    "SyntheticTrajectory",
    "simulate_2d_trajectory",
    "straightness_index",
    "zone_dwell_summary",
]

