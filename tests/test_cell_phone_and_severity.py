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
