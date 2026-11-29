"""
tests/test_cell_phone_and_severity.py — Unit test suite for cell phone gesture detection & severity triage.
"""
import pytest
from icsi.pose_estimator import get_pose_estimator
from icsi.temporal_engine import TemporalEngine, WorkerFrameSnapshot
from icsi.severity_engine import SeverityEngine


def test_phone_gesture_detection():
    """Verify PoseEstimator detects wrist near ear as cell phone gesture."""
    estimator = get_pose_estimator()
    
    # Keypoints with right wrist near right ear (holding phone to head)
    keypoints = {
        "nose": {"x": 100.0, "y": 50.0, "conf": 0.9},
        "right_ear": {"x": 120.0, "y": 50.0, "conf": 0.9},
        "right_wrist": {"x": 125.0, "y": 52.0, "conf": 0.9},
        "left_ear": {"x": 80.0, "y": 50.0, "conf": 0.9},
        "left_wrist": {"x": 60.0, "y": 150.0, "conf": 0.9},
    }
    
    is_gesture = estimator._detect_phone_gesture(keypoints, h=200.0)
    assert is_gesture is True


def test_temporal_cell_phone_event():
    """Verify TemporalEngine emits CELL_PHONE_USE event for sustained phone gesture."""
    engine = TemporalEngine()
    worker_id = "W-101"
    bbox = [100.0, 50.0, 200.0, 300.0]
    
    pose_phone = {
        "is_phone_gesture": True,
        "torso_angle_deg": 10.0,
        "head_tilt_deg": 5.0,
        "is_horizontal": False,
        "keypoints": {},
    }
    
    # Process multiple frames with phone gesture
    events = []
    for t in [1.0, 1.3, 1.6, 1.9]:
        res = engine.process_worker_frame(worker_id, bbox, pose_phone, timestamp=t)
        events.extend(res)
        
    assert any(e["type"] == "CELL_PHONE_USE" for e in events)
    phone_event = next(e for e in events if e["type"] == "CELL_PHONE_USE")
    assert phone_event["severity"] == "SAFETY_ALERT"
    assert phone_event["severity_level"] == 2


def test_severity_triage_classification():
    """Verify PPE violations are Level 1 (not CRITICAL) and Falls are Level 3."""
    # Routine PPE Violation (Level 1)
    ppe_meta = SeverityEngine.classify("NO-Hardhat")
    assert ppe_meta["level"] == 1
    assert ppe_meta["code"] == "VIOLATION"
    assert ppe_meta["color"] == "#f59e0b"

    # Behavioral Safety Alert (Level 2)
    phone_meta = SeverityEngine.classify("CELL_PHONE_USE")
    assert phone_meta["level"] == 2
    assert phone_meta["code"] == "SAFETY_ALERT"

    # Critical Medical Emergency (Level 3)
    fall_meta = SeverityEngine.classify("FALL")
    assert fall_meta["level"] == 3
    assert fall_meta["code"] == "EMERGENCY"


def test_bare_head_not_mapped_to_hardhat():
    from icsi.yolo_detector import PPE_CLASS_MAP
    assert "head" not in PPE_CLASS_MAP
    assert PPE_CLASS_MAP.get("helmet") == "hardhat"


def test_cell_phone_propagation_tracker_to_incident():
    from icsi.tracker import ByteTracker
    from icsi.incident_engine import IncidentEngine

    tracker = ByteTracker()
    engine = IncidentEngine()
    det = {
        "bbox": [100.0, 50.0, 220.0, 320.0],
        "confidence": 0.92,
        "ppe_status": {"hardhat": "compliant"},
        "missing_ppe": [],
        "compliant": True,
        "risk_level": "LOW",
        "has_cell_phone": True,
    }
    res = {}
    for _ in range(3):
        tracked = tracker.update([det])
        assert tracked[0]["has_cell_phone"] is True
        res = engine.process_frame_workers(None, tracked, zone="Zone A")

    assert any(a.get("type") == "CELL_PHONE_USE" for a in res.get("safety_alerts", []))


def test_fire_hazard_severity_is_level_3_emergency():
    fire_meta = SeverityEngine.classify("FIRE_HAZARD")
    assert fire_meta["level"] == 3
    assert fire_meta["code"] == "EMERGENCY"

    inc = SeverityEngine.format_incident("INC-FIRE", "ZONE", "FIRE_HAZARD", timestamp=100.0)
    assert inc["severity_level"] == 3
    assert inc["severity"] == "EMERGENCY"

    immob = SeverityEngine.format_incident(
        "INC-IMM", "W-1", "PROLONGED_IMMOBILITY", timestamp=100.0, context={"is_post_fall": True}
    )
    assert immob["severity_level"] == 3
    assert immob["severity"] == "EMERGENCY"
