"""
RoadWatch AI - Risk Analysis Module
This module implements rule-based, proximity and trajectory risk analysis
between pedestrians and vehicles to identify potential road safety hazards.
"""

from dataclasses import dataclass
import math
from typing import Optional

# Concept: Visible constant disclaimer required by project specification
DISCLAIMER: str = (
    "Experimental proximity-based alerts, not verified accident predictions. "
    "Proximity is measured between estimated ground contact points (bottom-center "
    "of bounding boxes) normalized by pedestrian height (~1.7 m per unit)."
)

# Concept: Sets for object classification
VEHICLE_CLASSES = {"Car", "Motorcycle", "Bus", "Truck", "Bicycle"}
PEDESTRIAN_CLASSES = {"Pedestrian"}

# Severity ranking for cooldown comparisons
SEVERITY_RANK = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
}


# Concept: Dataclass for structured risk event records
@dataclass
class RiskEvent:
    """Represents a flagged proximity risk event between a pedestrian and vehicle."""
    frame_number: int
    timestamp_sec: float
    pedestrian_id: int
    vehicle_id: int
    vehicle_type: str
    risk_level: str          # "Low", "Medium", or "High"
    distance_metric: float   # Normalized distance in pedestrian heights (~1.7 m each)
    reason: str


# Concept: Object-Oriented Programming (OOP) encapsulating risk rules & state
class RiskAnalyzer:
    """Evaluates spatial proximity and trajectory between pedestrians and vehicles."""

    def __init__(
        self,
        high_dist_threshold: float = 1.0,
        med_dist_threshold: float = 2.5,
        low_dist_threshold: float = 4.0,
        min_moving_speed: float = 0.02,
        rider_overlap_threshold: float = 0.30,
        cooldown_frames: int = 20,
    ) -> None:
        """Initialize analyzer with configurable thresholds.

        Args:
            high_dist_threshold: Max distance in ped heights for High risk (default 1.0).
            med_dist_threshold: Max distance in ped heights for Medium risk (default 2.5).
            low_dist_threshold: Max distance in ped heights for Low risk (default 4.0).
            min_moving_speed: Min speed in vehicle widths/frame to be considered moving.
            rider_overlap_threshold: Max overlap ratio to distinguish riders from pedestrians.
            cooldown_frames: Frame cooldown to prevent duplicate event flooding.
        """
        # Concept: Dictionary storing configurable risk parameters
        self.thresholds = {
            "high_distance": high_dist_threshold,
            "medium_distance": med_dist_threshold,
            "low_distance": low_dist_threshold,
            "min_moving_speed": min_moving_speed,
            "rider_overlap_threshold": rider_overlap_threshold,
            "cooldown_frames": cooldown_frames,
        }

        # Concept: Dictionaries maintaining state history across frames
        # Maps track_id -> list of (frame_number, (bottom_cx, bottom_y))
        self.trajectory_history: dict[int, list[tuple[int, tuple[int, int]]]] = {}

        # Maps (pedestrian_id, vehicle_id) -> (last_frame_alerted, highest_severity_str)
        self.cooldown_tracker: dict[tuple[int, int], tuple[int, str]] = {}

    def reset(self) -> None:
        """Reset internal trajectory and cooldown state for a new video run."""
        self.trajectory_history.clear()
        self.cooldown_tracker.clear()

    @staticmethod
    def calculate_normalized_distance(
        p_box: tuple[int, int, int, int],
        v_box: tuple[int, int, int, int],
        frame_shape: Optional[tuple[int, int]] = None,
    ) -> float:
        """Compute distance between ground contact points normalized by pedestrian height.

        Ground contact points are estimated as the bottom-center of each bounding box.
        The resulting unit is 'pedestrian heights' (~1.7 m), providing an intuitive,
        perspective-aware scale for road safety analysis.

        Args:
            p_box: (x1, y1, x2, y2) of pedestrian.
            v_box: (x1, y1, x2, y2) of vehicle.
            frame_shape: Optional (height, width) kept for API backward compatibility.

        Returns:
            Distance in pedestrian heights (rounded to 2 decimal places).
        """
        # Check if 4-coordinate bounding boxes are provided
        if len(p_box) == 4 and len(v_box) == 4:
            px1, py1, px2, py2 = p_box
            vx1, vy1, vx2, vy2 = v_box

            # Bottom-center ground contact points
            p_bottom_x = (px1 + px2) / 2.0
            p_bottom_y = float(py2)

            v_bottom_x = (vx1 + vx2) / 2.0
            v_bottom_y = float(vy2)

            dx = p_bottom_x - v_bottom_x
            dy = p_bottom_y - v_bottom_y
            pixel_distance = math.sqrt(dx * dx + dy * dy)

            # Normalise by pedestrian box height (rough proxy for ~1.7m real-world height)
            ped_height = max(float(py2 - py1), 1.0)
            return round(pixel_distance / ped_height, 2)

        # Fallback if 2D coordinate points (cx, cy) are passed
        dx = float(p_box[0] - v_box[0])
        dy = float(p_box[1] - v_box[1])
        pixel_distance = math.sqrt(dx * dx + dy * dy)
        if frame_shape and frame_shape[0] > 0 and frame_shape[1] > 0:
            diagonal = math.sqrt(float(frame_shape[0]**2 + frame_shape[1]**2))
            return round(pixel_distance / diagonal, 4)
        return round(pixel_distance, 2)

    @staticmethod
    def is_rider(
        ped_bbox: tuple[int, int, int, int],
        veh_bbox: tuple[int, int, int, int],
        vehicle_type: str,
        overlap_threshold: float = 0.30,
    ) -> bool:
        """Check if a pedestrian is riding the specified two-wheeled vehicle.

        Identifies cyclists and motorcyclists to prevent flagging normal riding
        behavior as a hazard. A pedestrian is considered a rider if the vehicle
        is a Bicycle or Motorcycle AND either:
          1. The pedestrian's bottom-center point lies inside the vehicle box.
          2. The intersection area over the pedestrian box area >= overlap_threshold.

        Args:
            ped_bbox: (px1, py1, px2, py2) of pedestrian.
            veh_bbox: (vx1, vy1, vx2, vy2) of vehicle.
            vehicle_type: Category name of the vehicle.
            overlap_threshold: Ratio of pedestrian area overlapping vehicle.

        Returns:
            True if pedestrian is riding the vehicle, False otherwise.
        """
        if vehicle_type not in {"Bicycle", "Motorcycle"}:
            return False

        px1, py1, px2, py2 = ped_bbox
        vx1, vy1, vx2, vy2 = veh_bbox

        # 1. Ground contact check: bottom-center of pedestrian inside vehicle box
        p_bottom_x = (px1 + px2) / 2.0
        p_bottom_y = float(py2)
        if (vx1 <= p_bottom_x <= vx2) and (vy1 <= p_bottom_y <= vy2):
            return True

        # 2. Area overlap check: intersection area / pedestrian area
        inter_x1 = max(px1, vx1)
        inter_y1 = max(py1, vy1)
        inter_x2 = min(px2, vx2)
        inter_y2 = min(py2, vy2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        ped_area = max((px2 - px1) * (py2 - py1), 1)
        overlap_ratio = inter_area / float(ped_area)

        return overlap_ratio >= overlap_threshold

    def _update_trajectory(
        self, track_id: int, frame_number: int, ground_point: tuple[int, int]
    ) -> None:
        """Maintain a rolling history of recent ground contact coordinates.

        Args:
            track_id: Unique object tracking ID.
            frame_number: Current video frame index.
            ground_point: (cx, bottom_y) ground contact coordinate tuple.
        """
        if track_id not in self.trajectory_history:
            self.trajectory_history[track_id] = []

        history = self.trajectory_history[track_id]
        history.append((frame_number, ground_point))

        # Keep only the last 10 observations to limit memory
        if len(history) > 10:
            self.trajectory_history[track_id] = history[-10:]

    def _is_closing_in(
        self,
        ped_id: int,
        veh_id: int,
        current_distance: float,
        ped_height: float,
    ) -> tuple[bool, float]:
        """Determine if vehicle is moving toward the pedestrian.

        Args:
            ped_id: Pedestrian track ID.
            veh_id: Vehicle track ID.
            current_distance: Current distance in pedestrian heights.
            ped_height: Height of the pedestrian box in pixels.

        Returns:
            Tuple of (is_closing_in: bool, estimated_speed_px_per_frame: float).
        """
        ped_hist = self.trajectory_history.get(ped_id, [])
        veh_hist = self.trajectory_history.get(veh_id, [])

        # Need at least 2 historical positions to estimate motion
        if len(veh_hist) < 2:
            return False, 0.0

        # Calculate vehicle displacement over past frames
        prev_veh_frame, prev_veh_pt = veh_hist[0]
        curr_veh_frame, curr_veh_pt = veh_hist[-1]
        frame_delta = max(curr_veh_frame - prev_veh_frame, 1)

        veh_dx = float(curr_veh_pt[0] - prev_veh_pt[0])
        veh_dy = float(curr_veh_pt[1] - prev_veh_pt[1])
        speed_px = math.sqrt(veh_dx * veh_dx + veh_dy * veh_dy) / frame_delta

        # Distance from older vehicle position to current or older pedestrian
        prev_ped_pt = ped_hist[0][1] if ped_hist else curr_veh_pt
        p_dx = float(prev_ped_pt[0] - prev_veh_pt[0])
        p_dy = float(prev_ped_pt[1] - prev_veh_pt[1])
        prev_pixel_dist = math.sqrt(p_dx * p_dx + p_dy * p_dy)
        prev_dist_norm = prev_pixel_dist / max(ped_height, 1.0)

        # Distance shrinking by at least 0.05 pedestrian heights indicates convergence
        is_closing = (prev_dist_norm - current_distance) > 0.05
        return is_closing, round(speed_px, 2)

    def evaluate_pair_risk(
        self,
        norm_dist: float,
        closing_in: bool,
        vehicle_speed: float,
    ) -> tuple[Optional[str], str]:
        """Apply transparent rules to classify risk level.

        Args:
            norm_dist: Distance in pedestrian heights (~1.7 m each).
            closing_in: True if vehicle is approaching pedestrian.
            vehicle_speed: Estimated vehicle speed in pixels per frame.

        Returns:
            Tuple of (risk_level: Optional[str], reason: str).
        """
        high_thresh = self.thresholds["high_distance"]
        med_thresh = self.thresholds["medium_distance"]
        low_thresh = self.thresholds["low_distance"]

        # High Risk: within high threshold (default <= 1.0 ped height)
        if norm_dist <= high_thresh:
            if closing_in:
                return (
                    "High",
                    f"Critical proximity ({norm_dist:.1f} ped heights) with approaching vehicle."
                )
            return (
                "Medium",
                f"Close proximity ({norm_dist:.1f} ped heights), vehicle near pedestrian ground location."
            )

        # Medium Risk: within medium threshold (default <= 2.5 ped heights)
        if norm_dist <= med_thresh:
            if closing_in:
                return (
                    "Medium",
                    f"Moderate proximity ({norm_dist:.1f} ped heights) with closing trajectory."
                )
            return (
                "Low",
                f"Cautionary proximity ({norm_dist:.1f} ped heights) without active approach."
            )

        # Low Risk: within low threshold (default <= 4.0 ped heights)
        # Requirement: Low strictly requires the vehicle to be moving toward the pedestrian
        if norm_dist <= low_thresh:
            if closing_in:
                return (
                    "Low",
                    f"Approaching vehicle detected within monitoring range ({norm_dist:.1f} ped heights)."
                )

        return None, ""

    def estimate_vehicle_speed(
        self, veh_id: int, veh_bbox: tuple[int, int, int, int]
    ) -> float:
        """Estimate vehicle speed in box widths per frame from recent track history.

        Args:
            veh_id: Vehicle tracking ID.
            veh_bbox: Current bounding box (x1, y1, x2, y2).

        Returns:
            Normalized speed (fraction of vehicle box width moved per frame).
        """
        veh_hist = self.trajectory_history.get(veh_id, [])
        if len(veh_hist) < 2:
            # Insufficient track history: treat as stationary (no events on initial frames)
            return 0.0

        prev_frame, prev_pt = veh_hist[0]
        curr_frame, curr_pt = veh_hist[-1]
        frame_delta = max(curr_frame - prev_frame, 1)

        dx = float(curr_pt[0] - prev_pt[0])
        dy = float(curr_pt[1] - prev_pt[1])
        disp_px = math.sqrt(dx * dx + dy * dy)
        speed_px_per_frame = disp_px / float(frame_delta)

        veh_width = max(float(veh_bbox[2] - veh_bbox[0]), 1.0)
        return round(speed_px_per_frame / veh_width, 4)

    def _should_suppress_by_cooldown(
        self,
        pair_key: tuple[int, int],
        current_frame: int,
        new_risk_level: str,
    ) -> bool:
        """Check cooldown rules to avoid alert flooding.

        Suppresses event if alerted within cooldown period, UNLESS the new
        event is of higher severity.

        Args:
            pair_key: (pedestrian_id, vehicle_id).
            current_frame: Current frame number.
            new_risk_level: "Low", "Medium", or "High".

        Returns:
            True if event should be suppressed, False if it should be emitted.
        """
        cooldown = self.thresholds["cooldown_frames"]

        if pair_key not in self.cooldown_tracker:
            self.cooldown_tracker[pair_key] = (current_frame, new_risk_level)
            return False

        last_frame, last_level = self.cooldown_tracker[pair_key]
        frames_elapsed = current_frame - last_frame

        # Escalate immediately if severity increased
        if SEVERITY_RANK[new_risk_level] > SEVERITY_RANK[last_level]:
            self.cooldown_tracker[pair_key] = (current_frame, new_risk_level)
            return False

        # Suppress if within cooldown window
        if frames_elapsed < cooldown:
            return True

        # Cooldown expired, allow new alert
        self.cooldown_tracker[pair_key] = (current_frame, new_risk_level)
        return False

    def analyze_frame(
        self,
        detections: list,
        frame_number: int,
        timestamp_sec: float,
        frame_shape: tuple[int, int],
    ) -> list[RiskEvent]:
        """Evaluate all pedestrian-vehicle pairs in the current frame.

        Args:
            detections: List of Detection objects in this frame.
            frame_number: Current frame index.
            timestamp_sec: Video timestamp in seconds.
            frame_shape: (height, width) of the frame.

        Returns:
            List of generated RiskEvent objects for this frame.
        """
        events: list[RiskEvent] = []

        # Update trajectory history with bottom-center ground contact points
        for det in detections:
            if det.track_id > 0:
                ground_pt = (
                    (det.bbox[0] + det.bbox[2]) // 2,
                    det.bbox[3],
                )
                self._update_trajectory(det.track_id, frame_number, ground_pt)

        # Concept: List comprehensions filtering pedestrians and vehicles
        pedestrians = [
            d for d in detections if d.class_name in PEDESTRIAN_CLASSES and d.track_id > 0
        ]
        vehicles = [
            d for d in detections if d.class_name in VEHICLE_CLASSES and d.track_id > 0
        ]

        # Concept: Nested loops evaluating every pedestrian-vehicle pair
        for ped in pedestrians:
            ped_h = float(ped.bbox[3] - ped.bbox[1])
            for veh in vehicles:
                # Rider check: skip if pedestrian is riding this bicycle or motorcycle
                if self.is_rider(
                    ped.bbox,
                    veh.bbox,
                    veh.class_name,
                    self.thresholds.get("rider_overlap_threshold", 0.30),
                ):
                    continue

                # Stationary vehicle check: suppress alerts if vehicle is parked / stationary
                veh_speed_norm = self.estimate_vehicle_speed(veh.track_id, veh.bbox)
                if veh_speed_norm < self.thresholds.get("min_moving_speed", 0.02):
                    continue

                dist = self.calculate_normalized_distance(
                    ped.bbox, veh.bbox, frame_shape
                )

                closing, speed = self._is_closing_in(
                    ped.track_id, veh.track_id, dist, ped_h
                )

                risk_level, reason = self.evaluate_pair_risk(
                    norm_dist=dist,
                    closing_in=closing,
                    vehicle_speed=speed,
                )

                if risk_level is None:
                    continue

                pair_key = (ped.track_id, veh.track_id)
                if self._should_suppress_by_cooldown(
                    pair_key, frame_number, risk_level
                ):
                    continue

                events.append(
                    RiskEvent(
                        frame_number=frame_number,
                        timestamp_sec=round(timestamp_sec, 2),
                        pedestrian_id=ped.track_id,
                        vehicle_id=veh.track_id,
                        vehicle_type=veh.class_name,
                        risk_level=risk_level,
                        distance_metric=dist,
                        reason=reason,
                    )
                )

        return events
