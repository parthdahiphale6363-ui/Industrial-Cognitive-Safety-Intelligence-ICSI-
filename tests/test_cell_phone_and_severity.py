"""
tests/test_cell_phone_and_severity.py — Unit test suite for cell phone gesture detection & severity triage.
"""
from icsi.pose_estimator import get_pose_estimator
from icsi.temporal_engine import TemporalEngine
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
    assert estimator.classify_phone_gesture(keypoints, h=200.0) == "call"


def test_temporal_cell_phone_event():
    """Phone object seen with the worker plus a call gesture -> CELL_PHONE_USE with high confidence."""
    engine = TemporalEngine()
    worker_id = "W-101"
    bbox = [100.0, 50.0, 200.0, 300.0]

    pose_phone = {
        "is_phone_gesture": True,
        "phone_gesture_type": "call",
        "has_cell_phone": True,
        "torso_angle_deg": 10.0,
        "head_tilt_deg": 5.0,
        "is_horizontal": False,
        "keypoints": {},
    }

    events = []
    for t in [1.0, 1.3, 1.6, 1.9]:
        events.extend(engine.process_worker_frame(worker_id, bbox, pose_phone, timestamp=t))

    assert any(e["type"] == "CELL_PHONE_USE" for e in events)
    phone_event = next(e for e in events if e["type"] == "CELL_PHONE_USE")
    assert phone_event["severity"] == "SAFETY_ALERT"
    assert phone_event["severity_level"] == 2
    assert phone_event["confidence"] >= 0.95


def test_phone_gesture_alone_is_not_phone_use():
    """Hand-at-ear or hands-together poses without a phone object (sleeping on arms, two-handed
    work, adjusting a hardhat) must not raise CELL_PHONE_USE, however long they last."""
    engine = TemporalEngine()
    bbox = [100.0, 50.0, 200.0, 300.0]
    types = set()
    for kind in ("call", "text"):
        for i in range(20):  # 6 s
            pose = {"phone_gesture_type": kind, "is_phone_gesture": True, "torso_angle_deg": 5.0, "keypoints": {}}
            types.update(e["type"] for e in engine.process_worker_frame(f"W-{kind}", bbox, pose, timestamp=10.0 + i * 0.3))
    assert "CELL_PHONE_USE" not in types


def test_single_frame_phone_detection_is_not_phone_use():
    engine = TemporalEngine()
    bbox = [100.0, 50.0, 200.0, 300.0]
    types = set()
    for i in range(10):
        pose = {"has_cell_phone": i == 3, "torso_angle_deg": 5.0, "keypoints": {}}
        types.update(e["type"] for e in engine.process_worker_frame("W-ONE", bbox, pose, timestamp=1.0 + i * 0.3))
    assert "CELL_PHONE_USE" not in types


def test_phone_object_detected_in_two_frames_is_phone_use():
    engine = TemporalEngine()
    bbox = [100.0, 50.0, 200.0, 300.0]
    pose = {"has_cell_phone": True, "torso_angle_deg": 5.0, "keypoints": {}}
    engine.process_worker_frame("W-OBJ", bbox, pose, timestamp=1.0)
    events = engine.process_worker_frame("W-OBJ", bbox, pose, timestamp=1.3)
    assert any(e["type"] == "CELL_PHONE_USE" for e in events)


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
