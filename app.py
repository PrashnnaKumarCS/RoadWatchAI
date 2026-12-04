"""
RoadWatch AI - Smart Road Safety Monitoring and Risk Analysis System
Streamlit Web Dashboard Application.
"""

from datetime import datetime
import os
from pathlib import Path
import tempfile
import time
from typing import Optional

# Concept: External library imports
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Concept: Local module imports from our modular architecture
from database import DatabaseManager
from detector import VideoDetector, Detection
from risk_analysis import RiskAnalyzer, RiskEvent, DISCLAIMER

# Page configuration
st.set_page_config(
    page_title="RoadWatch AI – Road Safety Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Concept: Caching expensive resources to optimize CPU performance
@st.cache_resource
def get_detector() -> VideoDetector:
    """Load and cache YOLOv8n detector instance across Streamlit reruns."""
    return VideoDetector(model_name="yolov8n.pt")


@st.cache_resource
def get_database() -> DatabaseManager:
    """Load and cache SQLite DatabaseManager instance."""
    return DatabaseManager(db_path=Path("database/roadwatch.db"))


def render_summary_text(analysis: dict) -> str:
    """Generate a clean, human-readable natural language summary from real metrics.

    Args:
        analysis: Dictionary containing processed video statistics.

    Returns:
        Formatted summary paragraph.
    """
    total_frames = analysis.get("processed_frames", 0)
    fps = analysis.get("processing_speed_fps", 0.0)
    vehicles = analysis.get("total_vehicles", 0)
    pedestrians = analysis.get("total_pedestrians", 0)
    risks = analysis.get("risk_events", [])

    high_c = sum(1 for r in risks if r.risk_level == "High")
    med_c = sum(1 for r in risks if r.risk_level == "Medium")
    low_c = sum(1 for r in risks if r.risk_level == "Low")

    summary = (
        f"**Executive Summary:** RoadWatch AI evaluated **{total_frames}** video "
        f"frames at an average CPU execution speed of **{fps:.1f} FPS**. "
        f"A total of **{vehicles}** unique vehicles and **{pedestrians}** unique "
        f"pedestrians were detected and tracked. "
    )

    if risks:
        summary += (
            f"The system flagged **{len(risks)}** potential proximity risk event(s) "
            f"consisting of **{high_c} High**, **{med_c} Medium**, and **{low_c} Low** "
            f"severity warnings. Detailed event timestamps and distance metrics are "
            f"tabulated below."
        )
    else:
        summary += (
            "No proximity risk events exceeded the configured safety thresholds "
            "during this observation window."
        )

    return summary


def plot_vehicle_categories(category_counts: dict[str, int]):
    """Create a bar chart showing the breakdown of detected vehicle types.

    Args:
        category_counts: Dictionary mapping category names to integer counts.
    """
    # Concept: Dictionary filtering using key-value comprehension
    vehicle_types = ["Car", "Bicycle", "Motorcycle", "Bus", "Truck"]
    counts = [category_counts.get(v, 0) for v in vehicle_types]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = ["#2ecc71", "#1abc9c", "#e67e22", "#3498db", "#9b59b6"]
    bars = ax.bar(vehicle_types, counts, color=colors, width=0.55)

    ax.set_ylabel("Unique Tracked Count", fontsize=9)
    ax.set_title("Vehicle Classification Breakdown", fontsize=11, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Label counts on top of bars
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    return fig


def plot_objects_over_time(per_frame_counts: list[dict]):
    """Create a time-series line plot of pedestrian and vehicle density.

    Args:
        per_frame_counts: List of dicts containing timestamp, pedestrians, vehicles.
    """
    if not per_frame_counts:
        return None

    # Concept: Converting list of dicts to a Pandas DataFrame for analysis
    df = pd.DataFrame(per_frame_counts)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(
        df["timestamp"],
        df["pedestrians"],
        label="Pedestrians",
        color="#f39c12",
        linewidth=2.0,
    )
    ax.plot(
        df["timestamp"],
        df["vehicles"],
        label="Vehicles",
        color="#2980b9",
        linewidth=2.0,
    )

    ax.set_xlabel("Video Timestamp (seconds)", fontsize=9)
    ax.set_ylabel("Active Objects in Frame", fontsize=9)
    ax.set_title("Traffic Density Over Time", fontsize=11, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    return fig


def plot_risk_distribution(risk_events: list):
    """Create a bar chart showing risk events grouped by severity tier.

    Args:
        risk_events: List of RiskEvent objects or dicts.
    """
    levels = ["Low", "Medium", "High"]
    level_counts = {"Low": 0, "Medium": 0, "High": 0}

    for ev in risk_events:
        lvl = ev.risk_level if hasattr(ev, "risk_level") else ev.get("risk_level", "Low")
        if lvl in level_counts:
            level_counts[lvl] += 1

    counts = [level_counts[l] for l in levels]
    bar_colors = ["#f1c40f", "#e67e22", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(levels, counts, color=bar_colors, width=0.5)

    ax.set_ylabel("Number of Events", fontsize=9)
    ax.set_title("Risk Events by Severity Level", fontsize=11, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    return fig


def main() -> None:
    """Main application routine managing Streamlit UI layout and event flow."""
    st.title("🚦 RoadWatch AI")
    st.caption(
        "Smart Road Safety Monitoring & Proximity Risk Analysis System "
        "— Lightweight CPU-optimized Prototype"
    )

    # Concept: Mandatory safety disclaimer prominently rendered
    st.warning(f"⚠️ **Notice**: {DISCLAIMER}")

    # Initialize services
    detector = get_detector()
    db = get_database()

    # Sidebar: Parameter controls
    st.sidebar.header("⚙️ Detection Settings")
    conf_thresh = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.15,
        max_value=0.85,
        value=0.40,
        step=0.05,
        help="Minimum confidence required for YOLO detection.",
    )

    frame_stride = st.sidebar.slider(
        "Frame Stride",
        min_value=1,
        max_value=6,
        value=2,
        step=1,
        help="Process every Nth frame to accelerate CPU execution.",
    )

    max_frames = st.sidebar.number_input(
        "Maximum Frames Cap",
        min_value=30,
        max_value=2000,
        value=300,
        step=30,
        help="Cap total processed frames to maintain responsive runtimes.",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("⚠️ Risk Thresholds (Pedestrian Heights)")
    high_dist = st.sidebar.slider(
        "High Risk Distance (ped heights)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Critical threshold: <= 1.0 pedestrian heights (~1.7 m).",
    )

    med_dist = st.sidebar.slider(
        "Medium Risk Distance (ped heights)",
        min_value=1.5,
        max_value=4.0,
        value=2.5,
        step=0.1,
        help="Moderate threshold: <= 2.5 pedestrian heights (~4.25 m).",
    )

    low_dist = st.sidebar.slider(
        "Low Risk Distance (ped heights)",
        min_value=2.5,
        max_value=6.0,
        value=4.0,
        step=0.2,
        help="Caution threshold: <= 4.0 pedestrian heights (~6.8 m, requires closing in).",
    )

    min_veh_speed = st.sidebar.slider(
        "Min Vehicle Speed (width/frame)",
        min_value=0.005,
        max_value=0.060,
        value=0.020,
        step=0.005,
        format="%.3f",
        help="Vehicles moving below this speed are treated as parked/stationary and ignored.",
    )

    cooldown_frames = st.sidebar.slider(
        "Alert Cooldown (Frames)",
        min_value=5,
        max_value=60,
        value=20,
        step=5,
        help="Suppress repeated alerts for the same pair within N frames.",
    )

    # Initialize Session State
    if "analysis_results" not in st.session_state:
        st.session_state["analysis_results"] = None
    if "video_filename" not in st.session_state:
        st.session_state["video_filename"] = ""

    # Navigation Tabs
    tab_analyze, tab_history = st.tabs(["📹 Analyse Video", "📚 Previous Records"])

    # =========================================================================
    # TAB 1: ANALYSE VIDEO
    # =========================================================================
    with tab_analyze:
        st.subheader("1. Upload Road Traffic Video")
        uploaded_file = st.file_uploader(
            "Select a recorded road video (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
        )

        # Quick sample video load helper
        sample_path = Path("assets/sample_traffic.mp4")
        use_sample = False
        if uploaded_file is None and sample_path.exists():
            if st.button("💡 Load Pre-installed Sample Video (assets/sample_traffic.mp4)"):
                use_sample = True

        can_process = uploaded_file is not None or use_sample

        if can_process:
            filename = (
                uploaded_file.name if uploaded_file is not None else "sample_traffic.mp4"
            )
            st.info(f"Target Video Ready: **{filename}**")

            if st.button("🚀 Start Safety Analysis", type="primary"):
                # Concept: File handling with temporary files and try/finally cleanup
                temp_input = None
                try:
                    if uploaded_file is not None:
                        # Write uploaded stream to temporary file on disk
                        suffix = Path(uploaded_file.name).suffix
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=suffix
                        ) as tmp:
                            tmp.write(uploaded_file.read())
                            temp_input = tmp.name
                        video_to_read = temp_input
                    else:
                        video_to_read = str(sample_path)

                    # Validate video using OpenCV
                    cap_test = cv2.VideoCapture(video_to_read)
                    readable, test_frame = cap_test.read()
                    cap_test.release()

                    if not readable or test_frame is None:
                        st.error(
                            "The uploaded file is corrupt or unreadable by OpenCV. "
                            "Please upload a valid road video clip."
                        )
                        return

                    # Configure RiskAnalyzer with sidebar thresholds
                    analyzer = RiskAnalyzer(
                        high_dist_threshold=high_dist,
                        med_dist_threshold=med_dist,
                        low_dist_threshold=low_dist,
                        min_moving_speed=min_veh_speed,
                        cooldown_frames=cooldown_frames,
                    )

                    # Destination output video path
                    output_annotated_path = (
                        Path("assets") / f"annotated_{int(time.time())}.mp4"
                    )

                    # Streamlit live progress indicators
                    st.write("---")
                    progress_bar = st.progress(0.0)
                    status_indicator = st.empty()

                    def streamlit_progress(current: int, total: int, speed: float):
                        pct = min(current / max(total, 1), 1.0)
                        progress_bar.progress(pct)
                        status_indicator.markdown(
                            f"**Processing Frame {current} / {total}** "
                            f"({int(pct * 100)}%) — "
                            f"Running at **{speed:.1f} FPS** on CPU"
                        )

                    # Concept: Core detection and tracking execution
                    results = detector.process_video(
                        video_path=video_to_read,
                        output_path=str(output_annotated_path),
                        conf_threshold=conf_thresh,
                        frame_stride=frame_stride,
                        max_frames=int(max_frames),
                        risk_analyzer=analyzer,
                        progress_callback=streamlit_progress,
                    )

                    # Store output in session state
                    st.session_state["analysis_results"] = results
                    st.session_state["video_filename"] = filename

                    # Concept: Persisting real results to SQLite database
                    db_data = {
                        "video_filename": filename,
                        "total_frames_processed": results["processed_frames"],
                        "total_vehicles": results["total_vehicles"],
                        "total_pedestrians": results["total_pedestrians"],
                        "car_count": results["unique_counts"].get("Car", 0),
                        "motorcycle_count": results["unique_counts"].get("Motorcycle", 0),
                        "bus_count": results["unique_counts"].get("Bus", 0),
                        "truck_count": results["unique_counts"].get("Truck", 0),
                        "bicycle_count": results["unique_counts"].get("Bicycle", 0),
                        "low_risk_count": sum(
                            1 for r in results["risk_events"] if r.risk_level == "Low"
                        ),
                        "medium_risk_count": sum(
                            1 for r in results["risk_events"] if r.risk_level == "Medium"
                        ),
                        "high_risk_count": sum(
                            1 for r in results["risk_events"] if r.risk_level == "High"
                        ),
                    }
                    new_id = db.save_analysis(db_data, results["risk_events"])
                    st.success(
                        f"Analysis complete! Run record permanently saved to SQLite (ID #{new_id})."
                    )

                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    st.error(
                        f"An error occurred while processing the video: {exc}. "
                        "Please check the terminal console for diagnostic details."
                    )
                finally:
                    # Clean up temporary uploaded file safely
                    if temp_input and os.path.exists(temp_input):
                        try:
                            os.remove(temp_input)
                        except OSError:
                            pass

        # Render Dashboard Results if available in Session State
        res = st.session_state["analysis_results"]
        if res is not None:
            st.write("---")
            st.header("📊 Road Safety Monitoring Dashboard")

            # Metrics Row (Real statistics only)
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Unique Vehicles", res["total_vehicles"])
            col2.metric("Unique Pedestrians", res["total_pedestrians"])

            all_events = res["risk_events"]
            col3.metric("Total Risk Events", len(all_events))
            high_count = sum(1 for e in all_events if e.risk_level == "High")
            med_count = sum(1 for e in all_events if e.risk_level == "Medium")
            low_count = sum(1 for e in all_events if e.risk_level == "Low")

            col4.metric("High Severity Risks", high_count)
            col5.metric("Med / Low Risks", f"{med_count} / {low_count}")

            # Natural language summary
            st.info(render_summary_text(res))

            # Concept: Conditional check handling edge case of zero detections
            if res["total_vehicles"] == 0 and res["total_pedestrians"] == 0:
                st.info(
                    "ℹ️ No vehicles or pedestrians were detected in this video at the current "
                    "confidence threshold. If objects are present, try lowering the "
                    "'Confidence Threshold' slider in the sidebar."
                )

            # Video & Previews Section
            st.subheader("🎬 Annotated Output Video")
            out_vid = res.get("output_video_path")
            codec_used = res.get("codec_used", "none")

            vid_col, preview_col = st.columns([1.2, 1.0])

            with vid_col:
                if out_vid and os.path.exists(out_vid) and os.path.getsize(out_vid) > 0:
                    # Attempt HTML5 video playback
                    st.video(out_vid)

                    # Video download button
                    with open(out_vid, "rb") as vf:
                        st.download_button(
                            label="⬇️ Download Processed Video (MP4)",
                            data=vf.read(),
                            file_name=f"roadwatch_annotated_{int(time.time())}.mp4",
                            mime="video/mp4",
                        )
                    st.caption(
                        f"Encoded with codec `{codec_used}`. If your browser does not "
                        f"support direct inline playback for this format, use the download "
                        f"button or inspect the sampled preview frames on the right."
                    )
                else:
                    st.warning("Video file not available.")

            with preview_col:
                st.markdown("**Sampled Annotated Keyframes:**")
                samples = res.get("sample_preview_frames", [])
                if samples:
                    # Show preview keyframes
                    preview_grid = st.columns(2)
                    for idx, s_frame in enumerate(samples[:4]):
                        with preview_grid[idx % 2]:
                            st.image(
                                s_frame,
                                caption=f"Keyframe {idx + 1}",
                                use_container_width=True,
                            )
                else:
                    st.info("No sampled keyframes captured.")

            # Analytical Charts Section
            st.subheader("📈 Statistical Analysis Charts")
            c_col1, c_col2 = st.columns(2)

            with c_col1:
                fig_cat = plot_vehicle_categories(res["unique_counts"])
                st.pyplot(fig_cat)

            with c_col2:
                fig_time = plot_objects_over_time(res["per_frame_counts"])
                if fig_time:
                    st.pyplot(fig_time)

            if all_events:
                fig_risk = plot_risk_distribution(all_events)
                st.pyplot(fig_risk)

            # Tabulated Risk Events & CSV Export
            st.subheader("📋 Flagged Proximity Risk Events")
            if all_events:
                # Concept: List of dictionaries converted to Pandas DataFrame
                records = [
                    {
                        "Frame": e.frame_number,
                        "Time (sec)": e.timestamp_sec,
                        "Pedestrian ID": f"#{e.pedestrian_id}",
                        "Vehicle ID": f"#{e.vehicle_id}",
                        "Vehicle Type": e.vehicle_type,
                        "Risk Level": e.risk_level,
                        "Distance (Ped Heights)": e.distance_metric,
                        "Assessment Reason": e.reason,
                    }
                    for e in all_events
                ]
                df_events = pd.DataFrame(records)
                st.dataframe(df_events, use_container_width=True)

                # CSV Download Button
                csv_bytes = df_events.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Risk Events Report (CSV)",
                    data=csv_bytes,
                    file_name=f"roadwatch_risk_events_{int(time.time())}.csv",
                    mime="text/csv",
                )
            else:
                st.success("✅ No proximity risk events detected with current settings.")

    # =========================================================================
    # TAB 2: PREVIOUS RECORDS
    # =========================================================================
    with tab_history:
        st.subheader("📚 Historical Video Analyses (SQLite Database)")
        analyses = db.get_all_analyses()

        if not analyses:
            st.info("No previous video analysis runs found in SQLite database.")
        else:
            # Summary Table of Past Analyses
            df_history = pd.DataFrame(analyses)
            columns_to_show = [
                "id",
                "analysed_at",
                "video_filename",
                "total_vehicles",
                "total_pedestrians",
                "car_count",
                "bicycle_count",
                "low_risk_count",
                "medium_risk_count",
                "high_risk_count",
            ]
            valid_cols = [c for c in columns_to_show if c in df_history.columns]
            st.dataframe(df_history[valid_cols], use_container_width=True)

            # Detailed Record Viewer
            st.write("---")
            st.subheader("🔍 Inspect Specific Run Details")

            run_options = {
                f"ID #{a['id']} - {a['video_filename']} ({a['analysed_at']})": a['id']
                for a in analyses
            }
            selected_label = st.selectbox(
                "Choose a run to inspect:", list(run_options.keys())
            )
            selected_id = run_options[selected_label]

            # Fetch details
            selected_run = next(a for a in analyses if a["id"] == selected_id)
            run_events = db.get_events_for_analysis(selected_id)

            # Display Run Metrics
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Vehicles", selected_run["total_vehicles"])
            m2.metric("Pedestrians", selected_run["total_pedestrians"])
            m3.metric("High Risks", selected_run["high_risk_count"])
            m4.metric("Medium Risks", selected_run["medium_risk_count"])
            m5.metric("Low Risks", selected_run["low_risk_count"])

            # Vehicle counts breakdown
            st.markdown(
                f"**Vehicle breakdown**: Cars: `{selected_run['car_count']}` | "
                f"Bicycles: `{selected_run['bicycle_count']}` | "
                f"Motorcycles: `{selected_run['motorcycle_count']}` | "
                f"Buses: `{selected_run['bus_count']}` | "
                f"Trucks: `{selected_run['truck_count']}`"
            )

            # Display Events for this run
            st.markdown(f"**Recorded Risk Events for Run #{selected_id}:**")
            if run_events:
                df_past_events = pd.DataFrame(run_events)
                cols_to_render = [
                    "frame_number",
                    "timestamp_sec",
                    "pedestrian_id",
                    "vehicle_id",
                    "vehicle_type",
                    "risk_level",
                    "distance_metric",
                    "reason",
                ]
                existing_cols = [
                    c for c in cols_to_render if c in df_past_events.columns
                ]
                st.dataframe(
                    df_past_events[existing_cols], use_container_width=True
                )

                # CSV Download of past events
                csv_past = df_past_events[existing_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"📥 Download Run #{selected_id} Risk CSV",
                    data=csv_past,
                    file_name=f"roadwatch_run_{selected_id}_events.csv",
                    mime="text/csv",
                )
            else:
                st.info("No risk events were recorded for this analysis run.")

            # Optional Delete Action
            if st.button(f"🗑️ Delete Run #{selected_id} from Database"):
                if db.delete_analysis(selected_id):
                    st.success(f"Run #{selected_id} deleted successfully.")
                    st.rerun()


if __name__ == "__main__":
    main()
