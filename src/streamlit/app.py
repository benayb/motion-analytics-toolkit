from __future__ import annotations

import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import motion_analytics_toolkit as ma

st.set_page_config(
    page_title="Motion Analytics Toolkit",
    page_icon="🧭",
    layout="wide",
)

st.title("2D Motion & Spatial Trajectory Explorer")
st.caption(
    "Upload a 2D tracking CSV (or use the built-in synthetic trajectory generator) "
    "to smooth coordinates, remove tracking artifacts, detect high-speed activity bouts, "
    "and analyze spatial zone occupancy."
)


# ---------------------------------------------------------------------------
# Helper: Generate downloadable sample CSV so users can test the pipeline without uploading their own data
# ---------------------------------------------------------------------------
@st.cache_data
def build_sample_csv(seed: int = 0) -> bytes:
    traj = ma.simulate_2d_trajectory(
        duration=120.0, fs=20.0, n_bouts=5, n_artifacts=4, dropout_rate=0.01, seed=seed
    )
    df = pd.DataFrame(
        {
            "time": traj.time,
            "x": traj.x,
            "y": traj.y,
        }
    )
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar: Data Source & Pipeline Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Data Input")
    data_mode = st.radio(
        "Source",
        ["Upload CSV", "Synthetic Demo Trajectory"],
        index=0,
    )

    uploaded_file = None
    if data_mode == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload your 2D tracking CSV here",
            type=["csv"],
            help=(
                "Expected format: rows = time samples, columns = x and y coordinates "
                "(plus an optional time column in seconds)."
            ),
        )
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=build_sample_csv(),
            file_name="sample_2d_trajectory.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()
    st.header("2. Trajectory Processing & Calibration")
    units_per_px = st.number_input(
        "Spatial scale (cm / pixel)",
        min_value=0.0001,
        value=1.0,
        step=0.1,
        format="%.4f",
        help="Multiply raw coordinates by this factor (e.g., cm/pixel or m/unit).",
    )
    smooth_sigma = st.slider(
        "Gaussian smoothing σ (samples)",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.5,
        help="0 = no smoothing. Uses NaN-safe normalized convolution.",
    )
    artifact_thresh = st.number_input(
        "Speed jump artifact threshold (cm/s)",
        min_value=0.1,
        value=40.0,
        step=5.0,
        help="Nulls out single-frame tracking artifacts where |Δspeed| exceeds this value.",
    )

    st.divider()
    st.header("3. Activity Bout Detection")
    speed_thresh = st.number_input("Speed threshold (cm/s)", min_value=0.1, value=15.0, step=1.0)
    min_dur_sec = st.number_input("Minimum bout duration (s)", min_value=0.05, value=0.75, step=0.25)
    merge_gap_sec = st.number_input(
        "Bridge short gaps up to (s)",
        min_value=0.0,
        value=0.15,
        step=0.05,
        help="Merges brief sub-threshold dips within an otherwise continuous movement bout.",
    )

    st.divider()
    st.header("4. Spatial Zones & Density")
    zone_mode = st.radio(
        "Zone definition",
        ["Center vs. Outer Box", "Custom Rectangular Zones", "Annulus Sector"],
        index=0,
    )
    kde_grid = st.slider("KDE heatmap resolution", min_value=25, max_value=100, value=60, step=5)


# ---------------------------------------------------------------------------
# Load Data (Uploaded CSV vs. Synthetic Trajectory)
# ---------------------------------------------------------------------------
x_raw: np.ndarray
y_raw: np.ndarray
time: np.ndarray
fs: float

if data_mode == "Upload CSV":
    if uploaded_file is None:
        st.info(
            "← **Upload a CSV file** in the sidebar to begin analysis or select **Synthetic Demo Trajectory**.  \n"
            "  Click **Download Sample CSV** to check the expected format."
        )
        with st.expander("Expected CSV Format", expanded=True):
            st.markdown(
                """
                - **Rows:** Sequential tracking frames (uniformly sampled).
                - **X & Y columns:** Numeric 2D position coordinates (NaNs for tracking dropouts are supported).
                - **Time column (optional):** Timestamps in seconds (e.g. `time`, `t`, `timestamp`). If omitted, sampling rate `fs` is entered manually.
                """
            )
        st.stop()

    raw_bytes = uploaded_file.getvalue()
    df = pd.read_csv(io.BytesIO(raw_bytes))

    with st.expander("Column Mapping & Preview", expanded=True):
        st.dataframe(df.head(8), use_container_width=True)
        all_cols = list(df.columns)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        if len(numeric_cols) < 2:
            st.error("CSV must contain at least two numeric columns for X and Y coordinates.")
            st.stop()

        c1, c2, c3, c4 = st.columns(4)
        default_x = next((c for c in numeric_cols if c.lower() in {"x", "pos_x", "x_pos", "lon", "longitude"}), numeric_cols[0])
        remaining_for_y = [c for c in numeric_cols if c != default_x]
        default_y = next((c for c in remaining_for_y if c.lower() in {"y", "pos_y", "y_pos", "lat", "latitude"}), remaining_for_y[0])
        default_time = next((c for c in numeric_cols if c.lower() in {"time", "t", "timestamp", "seconds"}), "<None>")

        x_col = c1.selectbox("X coordinate column", numeric_cols, index=numeric_cols.index(default_x))
        y_col = c2.selectbox("Y coordinate column", numeric_cols, index=numeric_cols.index(default_y))
        time_col = c3.selectbox(
            "Time column (optional)",
            ["<None>"] + numeric_cols,
            index=(["<None>"] + numeric_cols).index(default_time) if default_time in numeric_cols else 0,
        )

        if time_col != "<None>":
            time = df[time_col].to_numpy(dtype=float)
            dt = float(np.nanmedian(np.diff(time)))
            fs = round(1.0 / dt, 4) if dt > 0 else 20.0
            c4.metric("Inferred Sampling Rate (fs)", f"{fs} Hz")
        else:
            fs = float(c4.number_input("Sampling rate fs (Hz)", min_value=0.1, value=20.0, step=1.0))
            time = np.arange(len(df), dtype=float) / fs

        x_raw = df[x_col].to_numpy(dtype=float)
        y_raw = df[y_col].to_numpy(dtype=float)
else:
    traj = ma.simulate_2d_trajectory(
        duration=120.0, fs=20.0, n_bouts=5, n_artifacts=4, dropout_rate=0.01, seed=0
    )
    x_raw = traj.x
    y_raw = traj.y
    time = traj.time
    fs = traj.fs


# ---------------------------------------------------------------------------
# Run Trajectory Processing, Kinematics & Event Pipeline
# ---------------------------------------------------------------------------
xs, ys = ma.smooth_trajectory(x_raw, y_raw, sigma=float(smooth_sigma))
xs_cal = xs * float(units_per_px)
ys_cal = ys * float(units_per_px)

raw_speed = ma.speed_from_positions(xs, ys, timestamps=time, units_per_pixel=float(units_per_px))
clean_speed = ma.remove_speed_artifacts(raw_speed, threshold=float(artifact_thresh))
cum_dist = ma.cumulative_distance(xs, ys, units_per_pixel=float(units_per_px))
heading, turn_angle = ma.heading_and_turn_angles(xs_cal, ys_cal, degrees=True)
straightness = ma.straightness_index(xs_cal, ys_cal)

min_dur_samples = max(1, int(round(min_dur_sec * fs)))
merge_gap_samples = max(0, int(round(merge_gap_sec * fs)))
bouts = ma.detect_active_segments(
    clean_speed,
    threshold=float(speed_thresh),
    min_duration=min_dur_samples,
    merge_gap=merge_gap_samples,
)

dt_sec = 1.0 / fs
n_samples = len(xs_cal)
n_artifacts_flagged = int(np.isnan(clean_speed).sum() - np.isnan(raw_speed).sum())


# ---------------------------------------------------------------------------
# Build Spatial Zones
# ---------------------------------------------------------------------------
valid_mask = ~(np.isnan(xs_cal) | np.isnan(ys_cal))
if valid_mask.sum() < 2:
    st.error("Need at least 2 valid (non-NaN) coordinate samples to analyze trajectory.")
    st.stop()

xmin_data, xmax_data = float(np.nanmin(xs_cal)), float(np.nanmax(xs_cal))
ymin_data, ymax_data = float(np.nanmin(ys_cal)), float(np.nanmax(ys_cal))
x_span = max(xmax_data - xmin_data, 1.0)
y_span = max(ymax_data - ymin_data, 1.0)

rect_zones: dict[str, tuple[float, float, float, float]] | None = None
polygons: dict[str, np.ndarray] | None = None

if zone_mode == "Center vs. Outer Box":
    rect_zones = {
        "center": (
            round(xmin_data + 0.25 * x_span, 2),
            round(xmax_data - 0.25 * x_span, 2),
            round(ymin_data + 0.25 * y_span, 2),
            round(ymax_data - 0.25 * y_span, 2),
        ),
        "outer": (round(xmin_data, 2), round(xmax_data, 2), round(ymin_data, 2), round(ymax_data, 2)),
    }
    zone_labels = ma.classify_rectangular_zones(xs_cal, ys_cal, rect_zones)
elif zone_mode == "Custom Rectangular Zones":
    with st.sidebar:
        z_xmin = st.number_input("Target Zone X min", value=round(xmin_data + 0.2 * x_span, 2))
        z_xmax = st.number_input("Target Zone X max", value=round(xmax_data - 0.2 * x_span, 2))
        z_ymin = st.number_input("Target Zone Y min", value=round(ymin_data + 0.2 * y_span, 2))
        z_ymax = st.number_input("Target Zone Y max", value=round(ymax_data - 0.2 * y_span, 2))
    rect_zones = {
        "target_zone": (float(z_xmin), float(z_xmax), float(z_ymin), float(z_ymax)),
        "arena": (round(xmin_data, 2), round(xmax_data, 2), round(ymin_data, 2), round(ymax_data, 2)),
    }
    zone_labels = ma.classify_rectangular_zones(xs_cal, ys_cal, rect_zones)
else:
    cx = 0.5 * (xmin_data + xmax_data)
    cy = 0.5 * (ymin_data + ymax_data)
    max_r = 0.5 * min(x_span, y_span)
    with st.sidebar:
        a_start = st.slider("Sector start angle (deg)", 0, 360, 0)
        a_end = st.slider("Sector end angle (deg)", 0, 360, 120)
        r_in = st.number_input("Inner radius", min_value=0.0, value=round(0.25 * max_r, 2))
        r_out = st.number_input("Outer radius", min_value=0.1, value=round(0.95 * max_r, 2))
    sector_poly = ma.generate_annulus_sector(
        start_angle=float(a_start),
        end_angle=float(a_end),
        outer_radius=float(r_out),
        inner_radius=float(r_in),
        center=(cx, cy),
    )
    polygons = {"annulus_sector": sector_poly}
    in_sector = ma.point_in_polygon(xs_cal, ys_cal, sector_poly)
    zone_labels = np.where(in_sector, "annulus_sector", "outside").astype(object)
    zone_labels[~valid_mask] = None

dwell_summary = ma.zone_dwell_summary(zone_labels, dt=dt_sec)


# ---------------------------------------------------------------------------
# KPI Summary Banner
# ---------------------------------------------------------------------------
total_distance = float(cum_dist[-1])
mean_speed = float(np.nanmean(clean_speed))
peak_speed = float(np.nanmax(clean_speed)) if not np.isnan(clean_speed).all() else 0.0

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Distance", f"{total_distance:.1f} cm")
m2.metric("Mean / Peak Speed", f"{mean_speed:.1f} / {peak_speed:.1f}")
m3.metric("Straightness Index", f"{straightness:.3f}")
m4.metric("Activity Bouts", f"{len(bouts)}")
m5.metric("Duration", f"{time[-1] - time[0]:.1f} s")


# ---------------------------------------------------------------------------
# Tabbed Diagnostic Views
# ---------------------------------------------------------------------------
tab_spatial, tab_kin, tab_zones, tab_export = st.tabs(
    [
        "1. Spatial Path & Occupancy",
        "2. Speed & Activity Bouts",
        "3. Zone Dwell & Kinematics",
        "4. Export Processed Data",
    ]
)

with tab_spatial:
    fig_spatial, _ = ma.plot_trajectory_and_density(
        xs_cal,
        ys_cal,
        speed=clean_speed,
        rect_zones=rect_zones,
        polygons=polygons,
        grid_size=int(kde_grid),
        title="2D Trajectory Path & Smoothed Occupancy Heatmap",
    )
    st.pyplot(fig_spatial)
    plt.close(fig_spatial)

with tab_kin:
    fig_bouts, _ = ma.plot_speed_and_bouts(
        time,
        clean_speed,
        segments=bouts,
        threshold=float(speed_thresh),
        title="Instantaneous Speed & Detected High-Activity Bouts",
    )
    st.pyplot(fig_bouts)
    plt.close(fig_bouts)

    if bouts:
        bout_rows = []
        for idx, (s, e) in enumerate(bouts, start=1):
            t_start = float(time[s])
            t_end = float(time[min(e - 1, n_samples - 1)])
            seg_speed = clean_speed[s:e]
            bout_rows.append(
                {
                    "bout_id": idx,
                    "start_index": s,
                    "end_index": e,
                    "start_time_s": round(t_start, 3),
                    "end_time_s": round(t_end, 3),
                    "duration_s": round((e - s) * dt_sec, 3),
                    "mean_speed": round(float(np.nanmean(seg_speed)), 3),
                    "peak_speed": round(float(np.nanmax(seg_speed)), 3),
                    "distance_covered": round(float(cum_dist[min(e - 1, n_samples - 1)] - cum_dist[s]), 3),
                }
            )
        bouts_df = pd.DataFrame(bout_rows)
        st.subheader("Detected Activity Bouts")
        st.dataframe(bouts_df, width='stretch')
        st.download_button(
            label="⬇️ Download Activity Bouts CSV",
            data=bouts_df.to_csv(index=False).encode("utf-8"),
            file_name="detected_activity_bouts.csv",
            mime="text/csv",
        )
    else:
        st.info("No activity bouts met the current speed threshold and minimum duration criteria.")

with tab_zones:
    c_left, c_right = st.columns([1.1, 1.3])

    with c_left:
        st.subheader("Spatial Zone Dwell-Time Summary")
        if dwell_summary:
            dwell_df = pd.DataFrame.from_dict(dwell_summary, orient="index").reset_index()
            dwell_df = dwell_df.rename(columns={"index": "zone"})
            st.dataframe(dwell_df, width='stretch')
            st.download_button(
                label="⬇️ Download Zone Dwell Summary CSV",
                data=dwell_df.to_csv(index=False).encode("utf-8"),
                file_name="zone_dwell_summary.csv",
                mime="text/csv",
            )
        else:
            st.info("No trajectory points fell inside the defined spatial zones.")

    with c_right:
        st.subheader("Cumulative Distance & Turning Dynamics")
        fig_dyn, (ax_dist, ax_turn) = plt.subplots(
            2, 1, figsize=(7, 5), sharex=True, constrained_layout=True
        )
        ax_dist.plot(time, cum_dist, color="#38bdf8", linewidth=1.4)
        ax_dist.set_ylabel("Cum. Distance", color="#f8fafc")
        ax_dist.set_title(
            "Cumulative Distance & Frame-to-Frame Turn Angle",
            fontweight="bold",
            color="#f8fafc",
        )

        ax_turn.plot(time, turn_angle, color="#94a3b8", linewidth=0.75, alpha=0.85)
        ax_turn.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9)
        ax_turn.set_ylabel("Turn Angle (deg)", color="#f8fafc")
        ax_turn.set_xlabel("Time (s)", color="#f8fafc")

        fig_dyn.patch.set_facecolor("none")
        for ax in (ax_dist, ax_turn):
            ax.set_facecolor("none")
            ax.tick_params(colors="#94a3b8")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#475569")
            ax.spines["left"].set_color("#475569")

        st.pyplot(fig_dyn)
        plt.close(fig_dyn)

with tab_export:
    st.subheader("Frame-by-Frame Processed Trajectory Table")
    in_bout_flag = np.zeros(n_samples, dtype=bool)
    for s, e in bouts:
        in_bout_flag[s:e] = True

    processed_df = pd.DataFrame(
        {
            "time_s": time,
            "x_raw": x_raw,
            "y_raw": y_raw,
            "x_smoothed": xs_cal,
            "y_smoothed": ys_cal,
            "speed": clean_speed,
            "cumulative_distance": cum_dist,
            "heading_deg": heading,
            "turn_angle_deg": turn_angle,
            "zone": zone_labels,
            "in_active_bout": in_bout_flag,
        }
    )
    st.dataframe(processed_df.head(20), width='stretch')
    st.download_button(
        label="⬇️ Download Full Processed Trajectory CSV",
        data=processed_df.to_csv(index=False).encode("utf-8"),
        file_name="processed_motion_trajectory.csv",
        mime="text/csv",
    )
