"""
RoadWatch AI - Object Detection and Tracking Module
This module handles video ingestion, YOLOv8 tracking, bounding box
annotations, unique object counting, and risk visualization.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Callable, Optional
import cv2
import numpy as np

# Ensure Ultralytics settings/cache directory is local to avoid Windows permissions issues
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))
# Concept: Dataclass for structured, readable object representation
@dataclass
class Detection:
    """Represents a single detected and tracked road object."""
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: tuple[int, int]          # (cx, cy)

# Concept: Dictionary mapping COCO class IDs to human-readable names
COCO_CLASS_MAP = {
    0: "Pedestrian",  # COCO class 'person' mapped to Pedestrian
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# Concept: Sets used for membership testing
TRACK_CLASSES = list(COCO_CLASS_MAP.keys())
VEHICLE_CLASSES = {"Bicycle", "Car", "Motorcycle", "Bus", "Truck"}
PEDESTRIAN_CLASSES = {"Pedestrian"}

# Concept: Dictionary for visual styling (BGR color tuples for OpenCV)
CLASS_COLORS = {
    "Pedestrian": (0, 255, 255),    # Yellow
    "Car": (0, 200, 0),             # Green
    "Motorcycle": (0, 140, 255),    # Orange
    "Bus": (255, 0, 0),             # Blue
    "Truck": (180, 0, 180),         # Purple
    "Bicycle": (255, 255, 0),       # Cyan
}

RISK_COLORS = {
    "High": (0, 0, 255),            # Red
    "Medium": (0, 140, 255),        # Orange
    "Low": (0, 255, 255),           # Yellow
}

# Concept: Object-Oriented Programming (OOP) encapsulating detector logic
class VideoDetector:
    """Loads YOLO model, runs tracking on video frames, and writes annotations."""

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        """Initialize and load the lightweight YOLO model.

        Args:
            model_name: Filename of the model weights (defaults to yolov8n.pt).
        """
        self.model_name = model_name
        self.model = self._load_model(model_name)

    def _load_model(self, model_name: str):
        """Safely load YOLO model with clear error handling.

        Args:
            model_name: Model weights filename.

        Returns:
            Instantiated YOLO model.
        """
        # Concept: Exception handling for missing weights or connection issues
        try:
            from ultralytics import YOLO
            return YOLO(model_name)
        except ImportError as err:
            raise ImportError(
                "Ultralytics is not installed. Please run: pip install ultralytics"
            ) from err
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model '{model_name}'. If running for the "
                f"first time, an internet connection is required to download weights. "
                f"Original error: {exc}"
            ) from exc

    @staticmethod
    def resize_frame(
        frame: np.ndarray, max_width: int = 640
    ) -> tuple[np.ndarray, float]:
        """Resize frame proportionally to keep CPU inference fast.

        Args:
            frame: Input image array from OpenCV.
            max_width: Maximum allowable width in pixels.

        Returns:
            Tuple of (resized_frame, scale_factor).
        """
        # Concept: Operators (arithmetic for aspect ratio and scaling)
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame, 1.0

        scale = max_width / float(width)
        new_width = max_width
        new_height = int(height * scale)
        resized = cv2.resize(frame, (new_width, new_height))
        return resized, scale

    @staticmethod
    def create_video_writer(
        output_path: str, fps: float, width: int, height: int
    ) -> tuple[Optional[cv2.VideoWriter], str]:
        """Create a VideoWriter attempting avc1 first, falling back to mp4v.

        Args:
            output_path: File path where video will be written.
            fps: Video frames per second.
            width: Output frame width.
            height: Output frame height.

        Returns:
            Tuple of (cv2.VideoWriter instance or None, codec_name).
        """
        # Browser playback preference: avc1 (H.264) then mp4v
        codecs_to_try = ["avc1", "mp4v"]
        for codec in codecs_to_try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                output_path, cv2.CAP_FFMPEG, fourcc, fps, (width, height)
            )
            if not writer.isOpened():
                writer.release()
                writer = cv2.VideoWriter(
                    output_path, fourcc, fps, (width, height)
                )

            if writer.isOpened():
                return writer, codec
            writer.release()

        return None, "none"

    def draw_detections(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        """Draw bounding boxes and ID badges on the frame.

        Args:
            frame: Image array to draw onto.
            detections: List of Detection dataclass instances.

        Returns:
            Annotated frame.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS.get(det.class_name, (200, 200, 200))

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw background banner for label readability
            label = f"{det.class_name} #{det.track_id} ({det.confidence:.2f})"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )
            banner_y = max(y1 - text_h - baseline - 4, 0)
            cv2.rectangle(
                annotated,
                (x1, banner_y),
                (x1 + text_w + 4, banner_y + text_h + baseline + 4),
                color,
                -1,
            )
            # Draw white or black text depending on contrast
            cv2.putText(
                annotated,
                label,
                (x1 + 2, banner_y + text_h + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
            # Mark center point
            cv2.circle(annotated, det.center, 3, color, -1)

        return annotated

    def draw_risk_events(
        self,
        frame: np.ndarray,
        risk_events: list,
        detections: list[Detection],
    ) -> np.ndarray:
        """Draw connecting proximity lines and risk badges between objects.

        Args:
            frame: Image array to draw on.
            risk_events: List of RiskEvent objects for the current frame.
            detections: List of Detection objects in this frame.

        Returns:
            Frame with risk lines and warning labels.
        """
        if not risk_events:
            return frame

        annotated = frame.copy()
        # Concept: Dictionary lookup by track_id for instant retrieval
        det_map = {d.track_id: d for d in detections}

        for event in risk_events:
            ped = det_map.get(event.pedestrian_id)
            veh = det_map.get(event.vehicle_id)
            if not ped or not veh:
                continue

            color = RISK_COLORS.get(event.risk_level, (0, 255, 255))

            # Draw dashed or solid warning line between centers
            cv2.line(annotated, ped.center, veh.center, color, 2, cv2.LINE_AA)

            # Midpoint for badge placement
            mid_x = (ped.center[0] + veh.center[0]) // 2
            mid_y = (ped.center[1] + veh.center[1]) // 2

            badge_text = f"RISK: {event.risk_level.upper()}"
            cv2.putText(
                annotated,
                badge_text,
                (mid_x - 40, max(mid_y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated

    def extract_detections(self, yolo_result) -> list[Detection]:
        """Convert raw YOLO tracking results into clean Detection objects.

        Args:
            yolo_result: Single Ultralytics result object.

        Returns:
            List of parsed Detection dataclass instances.
        """
        detections: list[Detection] = []
        boxes = yolo_result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        # Concept: Loops and conditionals filtering valid tracked objects
        for box in boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            # Only retain road-safety relevant classes
            if class_id not in COCO_CLASS_MAP:
                continue

            # Assign track_id if confirmed, else -1 for unconfirmed tracks
            track_id = int(box.id[0].item()) if box.id is not None else -1

            class_name = COCO_CLASS_MAP[class_id]
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = (int(coords[0]), int(coords[1]),
                              int(coords[2]), int(coords[3]))
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detections.append(
                Detection(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                )
            )

        return detections

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        conf_threshold: float = 0.4,
        frame_stride: int = 2,
        max_frames: int = 600,
        target_width: int = 640,
        risk_analyzer: Optional[object] = None,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> dict:
        """Process video through detection, tracking, counting, and risk analysis.

        Args:
            video_path: Path to input video file.
            output_path: Optional path to save annotated output video.
            conf_threshold: Minimum detection confidence (0.0 to 1.0).
            frame_stride: Process every Nth frame for performance.
            max_frames: Maximum total frames to process.
            target_width: Resize width for CPU inference speed.
            risk_analyzer: Optional instance of RiskAnalyzer.
            progress_callback: Optional function(processed, total, current_fps).

        Returns:
            Dictionary containing counting results, statistics, and events.
        """
        # Concept: File handling and path validation
        v_path = Path(video_path)
        if not v_path.exists():
            raise FileNotFoundError(f"Input video file not found: {video_path}")

        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        effective_limit = min(total_source_frames, max_frames) \
            if total_source_frames > 0 else max_frames

        # Concept: Dictionaries and sets used for unique object counting
        seen_ids: dict[str, set[int]] = {
            category: set() for category in COCO_CLASS_MAP.values()
        }
        per_frame_counts: list[dict] = []
        all_risk_events: list = []
        sample_preview_frames: list[np.ndarray] = []

        writer = None
        codec_used = "none"
        start_time = time.time()
        frame_index = 0
        processed_count = 0

        # Concept: Exception handling ensuring video resources are freed
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_index += 1
                if frame_index > effective_limit:
                    break

                # Frame skipping for CPU efficiency
                if (frame_index - 1) % frame_stride != 0:
                    continue

                processed_count += 1
                resized, _ = self.resize_frame(frame, max_width=target_width)
                r_height, r_width = resized.shape[:2]

                # Initialize video writer on first processed frame
                if output_path and writer is None:
                    # Output video plays at effective processed FPS
                    out_fps = max(source_fps / frame_stride, 5.0)
                    writer, codec_used = self.create_video_writer(
                        output_path, out_fps, r_width, r_height
                    )

                # Concept: External library call (YOLO inference with tracking)
                results = self.model.track(
                    source=resized,
                    persist=True,
                    classes=TRACK_CLASSES,
                    conf=conf_threshold,
                    verbose=False,
                )

                # Extract typed detection objects
                detections = self.extract_detections(results[0])

                # Update unique tracking sets (only confirmed positive track IDs)
                for det in detections:
                    if det.track_id > 0:
                        seen_ids[det.class_name].add(det.track_id)

                # Time-series snapshot of objects in this specific frame
                current_timestamp = frame_index / source_fps
                frame_pedestrians = sum(
                    1 for d in detections if d.class_name in PEDESTRIAN_CLASSES
                )
                frame_vehicles = sum(
                    1 for d in detections if d.class_name in VEHICLE_CLASSES
                )
                per_frame_counts.append({
                    "frame": frame_index,
                    "timestamp": round(current_timestamp, 2),
                    "pedestrians": frame_pedestrians,
                    "vehicles": frame_vehicles,
                    "total": len(detections),
                })

                # Evaluate risk events if analyzer is provided
                frame_risks = []
                if risk_analyzer is not None and hasattr(risk_analyzer, "analyze_frame"):
                    frame_risks = risk_analyzer.analyze_frame(
                        detections=detections,
                        frame_number=frame_index,
                        timestamp_sec=current_timestamp,
                        frame_shape=(r_height, r_width),
                    )
                    all_risk_events.extend(frame_risks)

                # Draw annotations onto the frame
                annotated = self.draw_detections(resized, detections)
                if frame_risks:
                    annotated = self.draw_risk_events(
                        annotated, frame_risks, detections
                    )

                # Write annotated frame to output video
                if writer is not None:
                    writer.write(annotated)

                # Collect a small set of preview frames (RGB for Streamlit display)
                if len(sample_preview_frames) < 6 and (processed_count % 10 == 0 or processed_count == 1):
                    sample_preview_frames.append(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    )

                # Progress notification callback
                if progress_callback:
                    elapsed = time.time() - start_time
                    fps_now = processed_count / elapsed if elapsed > 0 else 0.0
                    progress_callback(processed_count, effective_limit, fps_now)

        finally:
            cap.release()
            if writer is not None:
                writer.release()

        # Compute final processing statistics
        elapsed_total = max(time.time() - start_time, 0.001)
        actual_fps = processed_count / elapsed_total

        # Concept: Dictionary comprehension calculating unique category counts
        unique_category_counts = {
            category: len(ids) for category, ids in seen_ids.items()
        }
        total_unique_vehicles = sum(
            unique_category_counts[cat] for cat in VEHICLE_CLASSES
        )
        total_unique_pedestrians = sum(
            unique_category_counts[cat] for cat in PEDESTRIAN_CLASSES
        )

        return {
            "total_frames_in_video": total_source_frames,
            "processed_frames": processed_count,
            "source_fps": source_fps,
            "processing_speed_fps": round(actual_fps, 2),
            "duration_sec": round(total_source_frames / source_fps, 2)
            if source_fps > 0 else 0.0,
            "unique_counts": unique_category_counts,
            "total_vehicles": total_unique_vehicles,
            "total_pedestrians": total_unique_pedestrians,
            "per_frame_counts": per_frame_counts,
            "risk_events": all_risk_events,
            "output_video_path": output_path,
            "codec_used": codec_used,
            "sample_preview_frames": sample_preview_frames,
        }


# Concept: Modular execution entry point for standalone CLI testing
if __name__ == "__main__":
    # Configurable test settings at the top of the self-test block
    TEST_VIDEO_PATH = "assets/sample_traffic.mp4"
    TEST_OUTPUT_PATH = "assets/test_annotated.mp4"
    TEST_MAX_FRAMES = 300
    TEST_FRAME_STRIDE = 2
    TEST_CONF_THRESHOLD = 0.40

    print("=" * 60)
    print("RoadWatch AI - Detector Core Self-Test (Phase 1/6)")
    print("=" * 60)

    sample_video = Path(TEST_VIDEO_PATH)
    if not sample_video.exists():
        print(f"Error: Test video not found at '{sample_video}'")
        print("Please verify the file path in TEST_VIDEO_PATH.")
        exit(1)

    output_test_video = Path(TEST_OUTPUT_PATH)

    print(f"Loading VideoDetector with YOLOv8n...")
    detector = VideoDetector(model_name="yolov8n.pt")
    print(f"Processing '{sample_video}' (capped at {TEST_MAX_FRAMES} frames)...")

    def cli_progress(current: int, total: int, speed: float) -> None:
        percent = int((current / max(total, 1)) * 100)
        print(
            f"\rProgress: [{current}/{total}] {percent}% | Speed: {speed:.1f} FPS",
            end="",
            flush=True,
        )

    results = detector.process_video(
        video_path=str(sample_video),
        output_path=str(output_test_video),
        conf_threshold=TEST_CONF_THRESHOLD,
        frame_stride=TEST_FRAME_STRIDE,
        max_frames=TEST_MAX_FRAMES,
        target_width=640,
        progress_callback=cli_progress,
    )
    print()  # Final newline to cleanly terminate in-place progress line

    # Verify output file existence and size
    if output_test_video.exists():
        file_size = output_test_video.stat().st_size
        print(f"Verified output file: {output_test_video} ({file_size} bytes)")
    else:
        print(f"Warning: Output video file not found at {output_test_video}")

    print("\n" + "-" * 40)
    print("PROCESSING SUMMARY (Real Numbers):")
    print("-" * 40)
    print(f"Frames processed : {results['processed_frames']}")
    print(f"Processing speed : {results['processing_speed_fps']} FPS")
    print(f"Output codec     : {results['codec_used']}")
    print(f"Output video     : {results['output_video_path']}")
    print(f"Total Vehicles   : {results['total_vehicles']}")
    print(f"Total Pedestrians: {results['total_pedestrians']}")
    print("\nPer-Category Unique Counts:")
    for cat, count in results["unique_counts"].items():
        print(f"  - {cat:12s}: {count}")
    print("=" * 60)
    print("Phase 1/6 detector self-test completed successfully!")
