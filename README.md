# motion-analytics-toolkit

Building blocks for 2D trajectory and spatial motion analysis: convert raw `(x, y, t)` tracking coordinates into artifact-cleaned speed and distance traces, detect threshold-and-duration activity bouts, classify spatial regions and dwell times, estimate smoothed 2D occupancy density, and generate trajectory visualizations.

Applies to any tracked-object setting such as a vehicle or drone on a route, a sports player on a pitch, a warehouse robot on a floor plan, a tracked subject in an arena.

![Spatial Trajectory and Occupancy Density](assets/spatial_summary.png)

## What it does

| Module | Purpose |
|---|---|
| `kinematics` | Convert `(x, y, t)` tracking data into instantaneous speed and cumulative distance with unit calibration, and null out single-frame marker-jump spikes |
| `trajectories` | NaN-safe Gaussian trajectory smoothing, step-by-step heading and wrapped turning angles, trajectory straightness index, and per-zone dwell-time / entry summaries |
| `events` | Detect threshold crossings (`rising`, `falling`, `both`) and contiguous above-threshold activity bouts with minimum-duration filtering and short-gap bridging |
| `zones` | Classify `(x, y)` coordinates into rectangular grids or rotated annulus sectors (ray-casting point-in-polygon), or compute a smoothed Gaussian KDE occupancy heatmap |
| `visualization` | Generate 2-panel trajectory + KDE occupancy density figures with zone overlays, and 1D speed traces with shaded activity bouts |
| `simulate` | Generate reproducible synthetic 2D bounded trajectories with injected high-speed movement bouts, tracking dropouts (`NaN`s), and single-frame jump artifacts |

## Install

```bash
git clone [https://github.com/benayb/motion-analytics-toolkit.git](https://github.com/benayb/motion-analytics-toolkit.git)
cd motion-analytics-toolkit
python -m pip install -e ".[dev]"
```

## Usage

### 1. Live Web App (No Installation Required)
Explore the dashboard directly in your browser using the built-in synthetic trajectory generator or uploading your own CSV:  
👉 **[Launch Motion Analytics App](https://motion-analytics.streamlit.app/)** (2D Motion & Spatial Trajectory Explorer)

### 2. Run Locally
From the root of the repository, launch the Streamlit dashboard:

```bash
streamlit run src/streamlit/app.py
```

### 3. Python API

```python
import numpy as np
from motion_analytics_toolkit import (
    simulate_2d_trajectory,
    smooth_trajectory, heading_and_turn_angles, straightness_index, zone_dwell_summary,
    speed_from_positions, cumulative_distance, remove_speed_artifacts,
    detect_active_segments, find_threshold_crossing,
    classify_rectangular_zones, generate_annulus_sector, rotate_points, point_in_polygon, occupancy_density,
    plot_trajectory_and_density, plot_speed_and_bouts,
)

# --- 1. simulate or load 2D tracking coordinates ---
traj = simulate_2d_trajectory(duration=120.0, fs=20.0, n_bouts=5, n_artifacts=4, seed=0)

# --- 2. smooth trajectory & compute kinematics ---
xs, ys = smooth_trajectory(traj.x, traj.y, sigma=1.5)
speed = speed_from_positions(xs, ys, timestamps=traj.time, units_per_pixel=1.0)
clean_speed = remove_speed_artifacts(speed, threshold=40.0)
dist = cumulative_distance(xs, ys)
tortuosity = straightness_index(xs, ys)

# --- 3. detect sustained high-speed activity bouts ---
bouts = detect_active_segments(clean_speed, threshold=15.0, min_duration=15, merge_gap=3)

# --- 4. spatial zone classification & dwell-time summary ---
arena_zones = {
    "center": (25.0, 75.0, 25.0, 75.0),
    "outer":  (0.0, 100.0, 0.0, 100.0),
}
zone_labels = classify_rectangular_zones(xs, ys, arena_zones)
dwell = zone_dwell_summary(zone_labels, dt=1.0 / traj.fs)

# --- 5. diagnostic figures ---
plot_trajectory_and_density(xs, ys, speed=clean_speed, rect_zones=arena_zones, save_path="assets/spatial_summary.png")
plot_speed_and_bouts(traj.time, clean_speed, bouts, threshold=15.0, save_path="assets/speed_bouts.png")
```

See [`notebooks/workflow.ipynb`](notebooks/workflow.ipynb) for a runnable demo on a synthetic trajectory.

## Project layout

```
motion-analytics-toolkit/
├── assets/
│   ├── spatial_summary.png      # 2D trajectory path + KDE occupancy heatmap
│   └── speed_bouts.png          # speed trace with highlighted activity bouts
├── src/motion_analytics_toolkit/
│   ├── kinematics.py            # speed_from_positions, cumulative_distance, remove_speed_artifacts
│   ├── trajectories.py          # smooth_trajectory, heading_and_turn_angles, straightness_index, zone_dwell_summary
│   ├── events.py                # detect_active_segments, find_threshold_crossing
│   ├── zones.py                 # classify_rectangular_zones, generate_annulus_sector, rotate_points, point_in_polygon, occupancy_density
│   ├── visualization.py         # plot_trajectory_and_density, plot_speed_and_bouts
│   └── simulate.py              # SyntheticTrajectory, simulate_2d_trajectory
├── tests/                       # pytest, synthetic trajectories only
├── notebooks/                   # runnable example workflow
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
