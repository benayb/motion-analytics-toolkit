# motion-analytics-toolkit

Building blocks for analyzing 2D motion and spatial position of any tracked object — a vehicle, a sports player, a robot, a drone. Three small modules, each independent:

| Module | What it does |
|---|---|
| `kinematics` | Turn a raw (x, y, t) trajectory into speed and cumulative distance, with an optional pixel-to-real-world unit conversion and artifact removal for implausible tracking jumps |
| `events` | Detect segments in a 1D signal via threshold + minimum-duration criteria (e.g. fast-movement segments from a speed trace), plus simple threshold-crossing detection |
| `zones` | Classify (x, y) points into spatial regions of a tracked space — rectangular grids (e.g. a floor plan, a court) or annulus sectors (ring-shaped wedges, e.g. a section of a circular track) — with rotation and point-in-polygon helpers; or build a smoothed occupancy-density heatmap independent of any zone definition |

Every function takes plain numpy arrays and floats. No file formats, no tracking-software-specific data structures, no domain parameters. You bring in your own region dimensions, thresholds, and sampling rate.

## Install

```bash
git clone https://github.com/benayb/motion-analytics-toolkit.git
cd motion-analytics-toolkit
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from motion_analytics_toolkit import (
    speed_from_positions, cumulative_distance, remove_speed_artifacts,
    detect_active_segments,
    classify_rectangular_zones, generate_annulus_sector, point_in_polygon, rotate_points,
    occupancy_density,
)

# --- kinematics ---
speed = speed_from_positions(x, y, timestamps=1/30, units_per_pixel=0.05)  # cm/s, 30 fps, 0.05 cm/px
speed = remove_speed_artifacts(speed, threshold=200.0)  # null out implausible tracking jumps
distance = cumulative_distance(x, y, units_per_pixel=0.05)

# --- events: find fast-movement segments from the speed trace ---
segments = detect_active_segments(speed, threshold=3.0, min_duration=15, merge_gap=3)  # >=0.5s segments at 30fps

# --- zones: a court split into center / boundary regions ---
zones = {
    "center": (30, 70, 30, 70),
    "court": (0, 100, 0, 100),
}
labels = classify_rectangular_zones(x, y, zones)

# --- zones: a wedge-shaped lane of a circular track ---
lane = generate_annulus_sector(start_angle=0, end_angle=90, outer_radius=50, inner_radius=40)
in_lane = point_in_polygon(x, y, lane)

# --- zones: a smoothed heatmap of where time was spent, with no predefined regions ---
xi, yi, density = occupancy_density(x, y, grid_size=50)
```

See [`notebooks/example_workflow.ipynb`](notebooks/example_workflow.ipynb) for a runnable demo on a synthetic trajectory.

## Project layout

```
motion-analytics-toolkit/
├── src/motion_analytics_toolkit/
│   ├── kinematics.py   # speed_from_positions, cumulative_distance, remove_speed_artifacts
│   ├── events.py        # detect_active_segments, find_threshold_crossing
│   └── zones.py          # classify_rectangular_zones, generate_annulus_sector,
│                          #   rotate_points, point_in_polygon, occupancy_density
├── tests/                 # pytest, synthetic trajectories only
├── notebooks/              # runnable example workflow
├── pyproject.toml
└── requirements.txt
```

## Design notes

- **No region or object specifics hard-coded.** Area/zone boundaries, thresholds, wedge angles, and unit conversions are all user-supplied arguments, so the same functions work for a sports court, a warehouse floor plan, a circular track, or any other tracked-region setup.
- **`point_in_polygon` is a from-scratch ray-casting implementation** rather than a `shapely` dependency; `occupancy_density` does pull in `scipy` for its Gaussian KDE, since a KDE is a well-defined standard tool.
- **`remove_speed_artifacts` nulls rather than interpolates.** A flagged sample becomes NaN— users can choose their own interpolation strategy downstream (or none).
- **NaN handling is explicit and documented per-function**, since real tracking data always has some low-confidence/missing frames: `speed_from_positions` propagates NaN (a real gap in this instant), `cumulative_distance` treats NaN steps as zero displacement (better for a running total), `detect_active_segments` treats NaN as below-threshold, `occupancy_density` drops NaN points before estimation.

## Testing

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
