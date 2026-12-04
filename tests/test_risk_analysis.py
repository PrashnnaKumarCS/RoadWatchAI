"""
Unit tests for RoadWatch AI Risk Analysis Module.
Tests verify ground contact point distance math, pedestrian-height normalization,
closing-in motion requirements for Low risk, and cooldown mechanics.
"""

import sys
from pathlib import Path

# Add project root directory to sys.path so modules can be imported directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detector import Detection
from risk_analysis import RiskAnalyzer, RiskEvent, DISCLAIMER


def create_test_detection(
    track_id: int,
    class_name: str,
    cx: int,
    cy: int,
    box_width: int = 40,
    box_height: int = 80,
) -> Detection:
    """Helper function to create a test Detection with defined box dimensions."""
    half_w = box_width // 2
    half_h = box_height // 2
    x1 = cx - half_w
    y1 = cy - half_h
    x2 = cx + half_w
    y2 = cy + half_h
    return Detection(
        track_id=track_id,
        class_id=0 if class_name == "Pedestrian" else 2,
        class_name=class_name,
        confidence=0.90,
        bbox=(x1, y1, x2, y2),
        center=(cx, cy),
    )


def test_disclaimer_present() -> None:
    """Ensure the required legal/academic safety disclaimer is present."""
    assert "Experimental proximity-based alerts" in DISCLAIMER
    assert "not verified accident predictions" in DISCLAIMER
    assert "pedestrian" in DISCLAIMER.lower()


def test_pedestrian_height_distance_calculation() -> None:
    """Verify ground contact distance normalized by pedestrian box height."""
    analyzer = RiskAnalyzer()

    # Pedestrian box: height = 100 pixels, bottom-center = (120, 200)
    ped_box = (100, 100, 140, 200)

    # Test 1: Zero distance (identical ground contact point)
    veh_box_same = (100, 120, 140, 200)
    d_zero = analyzer.calculate_normalized_distance(ped_box, veh_box_same)
    assert d_zero == 0.0

    # Test 2: Vehicle bottom-center at (250, 200) -> dx = 130, dy = 0
    # Normalized by ped_height (100 px) -> 130 / 100 = 1.30 pedestrian heights
    veh_box_130 = (200, 100, 300, 200)
    d_norm = analyzer.calculate_normalized_distance(ped_box, veh_box_130)
    assert d_norm == 1.30


def test_evaluate_pair_risk_rules() -> None:
    """Test pure rule classification against pedestrian-height thresholds."""
    analyzer = RiskAnalyzer(
        high_dist_threshold=1.0,
        med_dist_threshold=2.5,
        low_dist_threshold=4.0,
    )

    # High Risk: Proximity <= 1.0 AND closing in
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=0.8, closing_in=True, vehicle_speed=8.0)
    assert risk == "High"

    # Medium Risk: Proximity <= 1.0 BUT not closing in
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=0.8, closing_in=False, vehicle_speed=0.0)
    assert risk == "Medium"

    # Medium Risk: Proximity <= 2.5 AND closing in
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=2.0, closing_in=True, vehicle_speed=6.0)
    assert risk == "Medium"

    # Low Risk: Proximity <= 2.5 BUT not closing in
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=2.0, closing_in=False, vehicle_speed=0.0)
    assert risk == "Low"

    # Low Risk: Proximity between 2.5 and 4.0 AND closing in
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=3.5, closing_in=True, vehicle_speed=5.0)
    assert risk == "Low"

    # Crucial Requirement: Proximity between 2.5 and 4.0 WITHOUT closing in -> MUST BE SUPPRESSED (None)
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=3.5, closing_in=False, vehicle_speed=0.0)
    assert risk is None, "Low risk outside 2.5 heights must strictly require closing-in trajectory"

    # Safe: Beyond low threshold (> 4.0 ped heights)
    risk, _ = analyzer.evaluate_pair_risk(norm_dist=5.0, closing_in=True, vehicle_speed=10.0)
    assert risk is None


def test_ignore_pedestrian_pedestrian_and_vehicle_vehicle() -> None:
    """Verify that only pedestrian-vehicle pairs are analyzed for risk."""
    analyzer = RiskAnalyzer()
    frame_shape = (480, 640)

    # Frame with 2 pedestrians close to each other
    ped1 = create_test_detection(track_id=1, class_name="Pedestrian", cx=100, cy=100)
    ped2 = create_test_detection(track_id=2, class_name="Pedestrian", cx=105, cy=105)
    events_ped = analyzer.analyze_frame([ped1, ped2], frame_number=1, timestamp_sec=0.1, frame_shape=frame_shape)
    assert len(events_ped) == 0, "Pedestrian-pedestrian pairs should not generate events"

    # Frame with 2 cars close to each other
    car1 = create_test_detection(track_id=3, class_name="Car", cx=200, cy=200)
    car2 = create_test_detection(track_id=4, class_name="Car", cx=205, cy=205)
    events_veh = analyzer.analyze_frame([car1, car2], frame_number=2, timestamp_sec=0.2, frame_shape=frame_shape)
    assert len(events_veh) == 0, "Vehicle-vehicle pairs should not generate risk events"


def test_cooldown_deduplication() -> None:
    """Verify that repeated events within cooldown window are suppressed unless escalating."""
    analyzer = RiskAnalyzer(
        high_dist_threshold=1.0,
        med_dist_threshold=2.5,
        low_dist_threshold=4.0,
        min_moving_speed=0.01,
        cooldown_frames=10,
    )
    frame_shape = (480, 640)

    # Pedestrian with height = 80 px
    ped = create_test_detection(track_id=10, class_name="Pedestrian", cx=100, cy=100, box_height=80)

    # Frame 0 establishes baseline trajectory: car approaching from 265
    car_f0 = create_test_detection(track_id=20, class_name="Car", cx=265, cy=100, box_width=40, box_height=80)
    analyzer.analyze_frame([ped, car_f0], frame_number=0, timestamp_sec=0.0, frame_shape=frame_shape)

    # Frame 1: Car moves to 260 -> closing in, dist = 160/80 = 2.0 (Medium risk). Triggers first event.
    car_f1 = create_test_detection(track_id=20, class_name="Car", cx=260, cy=100, box_width=40, box_height=80)
    events_f1 = analyzer.analyze_frame([ped, car_f1], frame_number=1, timestamp_sec=0.1, frame_shape=frame_shape)
    assert len(events_f1) == 1
    assert events_f1[0].risk_level == "Medium"

    # Frame 2: Car moves to 258 -> closing in, still Medium risk. Same severity within cooldown -> SUPPRESSED!
    car_f2 = create_test_detection(track_id=20, class_name="Car", cx=258, cy=100, box_width=40, box_height=80)
    events_f2 = analyzer.analyze_frame([ped, car_f2], frame_number=2, timestamp_sec=0.2, frame_shape=frame_shape)
    assert len(events_f2) == 0, "Event within cooldown window must be suppressed"

    # Frame 5: Car moves critically close (cx=150 -> dist = 50/80 = 0.625 <= 1.0) -> Escalates to High risk!
    car_critical = create_test_detection(track_id=20, class_name="Car", cx=150, cy=100, box_width=40, box_height=80)
    events_f5 = analyzer.analyze_frame([ped, car_critical], frame_number=5, timestamp_sec=0.5, frame_shape=frame_shape)
    assert len(events_f5) == 1
    assert events_f5[0].risk_level == "High"

    # Frame 25: Cooldown expired (25 - 5 = 20 > 10) -> can emit again
    car_f25 = create_test_detection(track_id=20, class_name="Car", cx=148, cy=100, box_width=40, box_height=80)
    events_f25 = analyzer.analyze_frame([ped, car_f25], frame_number=25, timestamp_sec=2.5, frame_shape=frame_shape)
    assert len(events_f25) == 1


def test_stationary_parked_vehicle_suppressed() -> None:
    """Verify that stationary/parked vehicles do not trigger risk events."""
    analyzer = RiskAnalyzer(
        high_dist_threshold=1.0,
        med_dist_threshold=2.5,
        low_dist_threshold=4.0,
        min_moving_speed=0.02,
    )
    frame_shape = (480, 640)

    # Stationary car at cx=130, cy=100 with width=60, height=40
    # Pedestrian at cx=100, cy=100 with height=80 -> distance = 30px / 80px = 0.38 ped heights (critical proximity!)
    ped = create_test_detection(track_id=1, class_name="Pedestrian", cx=100, cy=100, box_height=80)
    parked_car = create_test_detection(track_id=2, class_name="Car", cx=130, cy=100, box_width=60, box_height=40)

    # Frame 1: Initial observation (too little history: must not generate events)
    events_f1 = analyzer.analyze_frame([ped, parked_car], frame_number=1, timestamp_sec=0.1, frame_shape=frame_shape)
    assert len(events_f1) == 0, "Frame 1: Too little history must not trigger events"

    # Frame 2 to 5: Car remains exactly stationary at cx=130, cy=100
    for f in range(2, 6):
        events = analyzer.analyze_frame([ped, parked_car], frame_number=f, timestamp_sec=f * 0.1, frame_shape=frame_shape)
        assert len(events) == 0, f"Frame {f}: Stationary parked car must not trigger risk events"

    # Now verify: If car MOVES actively (dx = 70px over 1 frame), an event IS generated!
    moving_car = create_test_detection(track_id=3, class_name="Car", cx=200, cy=100, box_width=60, box_height=40)
    analyzer.analyze_frame([ped, moving_car], frame_number=10, timestamp_sec=1.0, frame_shape=frame_shape)
    moving_car_step2 = create_test_detection(track_id=3, class_name="Car", cx=130, cy=100, box_width=60, box_height=40)
    events_moving = analyzer.analyze_frame([ped, moving_car_step2], frame_number=11, timestamp_sec=1.1, frame_shape=frame_shape)
    assert len(events_moving) > 0, "Moving vehicle within critical distance must trigger event"


def test_rider_detection_suppressed() -> None:
    """Verify that cyclists and motorcyclists are identified as riders and skipped."""
    analyzer = RiskAnalyzer(rider_overlap_threshold=0.30)
    frame_shape = (480, 640)

    # 1. Cyclist: Pedestrian mounted on a bicycle
    # Pedestrian bbox: (100, 50, 140, 130), bottom-center = (120, 130)
    # Bicycle bbox: (90, 90, 150, 150) -> bottom-center of pedestrian is inside bicycle box
    rider_ped = create_test_detection(track_id=1, class_name="Pedestrian", cx=120, cy=90, box_width=40, box_height=80)
    bicycle = create_test_detection(track_id=2, class_name="Bicycle", cx=120, cy=120, box_width=60, box_height=60)

    assert analyzer.is_rider(rider_ped.bbox, bicycle.bbox, "Bicycle", 0.30) is True

    # Frame analysis validation: rider pair must be ignored (0 risk events)
    events_rider = analyzer.analyze_frame([rider_ped, bicycle], frame_number=1, timestamp_sec=0.1, frame_shape=frame_shape)
    assert len(events_rider) == 0, "Cyclist rider pair must be ignored"

    # 2. Non-rider: Pedestrian walking next to a bicycle (no heavy overlap)
    walking_ped = create_test_detection(track_id=3, class_name="Pedestrian", cx=220, cy=90, box_width=40, box_height=80)
    assert analyzer.is_rider(walking_ped.bbox, bicycle.bbox, "Bicycle", 0.30) is False

    # 3. Car check: Overlapping car is NOT a bicycle/motorcycle rider
    car = create_test_detection(track_id=4, class_name="Car", cx=120, cy=120, box_width=60, box_height=60)
    assert analyzer.is_rider(rider_ped.bbox, car.bbox, "Car", 0.30) is False


if __name__ == "__main__":
    print("=" * 60)
    print("Running RoadWatch AI - Refined Risk Analysis Unit Tests")
    print("=" * 60)

    test_disclaimer_present()
    print("[PASS] Disclaimer check (ground contact & pedestrian heights)")

    test_pedestrian_height_distance_calculation()
    print("[PASS] Ground contact distance normalized by pedestrian height")

    test_evaluate_pair_risk_rules()
    print("[PASS] Risk rules (Low strictly requires closing in)")

    test_ignore_pedestrian_pedestrian_and_vehicle_vehicle()
    print("[PASS] Pair category filtering (pedestrian-vehicle only)")

    test_cooldown_deduplication()
    print("[PASS] Cooldown deduplication and severity escalation")

    test_stationary_parked_vehicle_suppressed()
    print("[PASS] Stationary/parked vehicle suppression")

    test_rider_detection_suppressed()
    print("[PASS] Rider detection suppression (Bicycle & Motorcycle)")

    print("=" * 60)
    print("All 7 unit test suites PASSED successfully!")
    print("=" * 60)
