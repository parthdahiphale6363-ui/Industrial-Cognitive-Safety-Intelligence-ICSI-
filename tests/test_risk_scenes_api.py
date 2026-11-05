"""
tests/test_risk_scenes_api.py — Unit & Integration tests for Risk Scene Detections.

Verifies:
1. FireDetector visual flame detection & bounding boxes
2. YOLODetector cell phone rule handling
3. IncidentEngine behavior event processing, worker risk badges, and fire hazard routing
4. Live Camera & Video detection API output schema
"""
import numpy as np
from fastapi.testclient import TestClient

from icsi.api_gateway import app
from icsi.fire_detector import get_fire_detector
from icsi.incident_engine import get_incident_engine
from icsi.yolo_detector import get_detector


def test_fire_detector_flame_detection():
    detector = get_fire_detector()

    # Black canvas - no fire
    black_img = np.zeros((200, 200, 3), dtype=np.uint8)
    res_black = detector.detect(black_img)
    assert res_black["has_fire"] is False
    assert len(res_black["bboxes"]) == 0

    # Synthetic bright flame patch (bright orange/red RGB=(240, 120, 20) -> BGR=(20, 120, 240))
    flame_img = np.zeros((200, 200, 3), dtype=np.uint8)
    flame_img[50:100, 50:100] = [20, 120, 240]  # BGR

    res_flame = detector.detect(flame_img)
    assert res_flame["has_fire"] is True
    assert res_flame["confidence"] >= 0.65
    assert len(res_flame["bboxes"]) > 0
    assert res_flame["hazard_type"] == "FLAME"


def test_yolo_detector_cell_phone_rule():
    detector = get_detector()
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

    # analyze_workers with cell_phone rule enabled
    res = detector.analyze_workers(
        dummy_img,
        rules={"hardhat": True, "vest": True, "cell_phone": True},
        apply_clahe=False,
    )
    assert "workers" in res
    assert "all_detections" in res
    assert "summary" in res


def test_incident_engine_risk_badges_and_fire():
    engine = get_incident_engine()

    # Image with bright flame patch
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    img[40:120, 40:120] = [15, 130, 250]  # Flame BGR

    mock_workers = [
        {
            "worker_id": "W-901",
            "bbox": [50.0, 50.0, 150.0, 250.0],
            "confidence": 0.88,
            "compliant": True,
            "missing_ppe": [],
            "ppe_status": {"hardhat": {"detected": True}},
        }
    ]

    res = engine.process_frame_workers(
        image=img,
        tracked_workers=mock_workers,
        zone="Live Camera",
        frame_id=1,
    )

    assert "processed_workers" in res
    assert len(res["processed_workers"]) == 1
    worker = res["processed_workers"][0]

    assert "pose_data" in worker
    assert "behavior_events" in worker
    assert "risk_badges" in worker
    assert isinstance(worker["risk_badges"], list)

    # Verify fire hazard was detected and escalated to active emergencies
    assert "fire_hazard" in res
    assert res["fire_hazard"].get("has_fire") is True
    assert len(res["active_emergencies"]) >= 1
    fire_emergencies = [e for e in res["active_emergencies"] if e.get("type") == "FIRE_HAZARD"]
    assert len(fire_emergencies) >= 1


def test_api_detect_yolo_with_risk_rules():
    client = TestClient(app)

    # Create dummy base64 100x100 white JPEG
    import base64

    import cv2
    test_img = np.ones((100, 100, 3), dtype=np.uint8) * 200
    _, buf = cv2.imencode(".jpg", test_img)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

    payload = {
        "image": b64,
        "zone": "Live Camera",
        "frame_id": 42,
        "rules": {
            "hardhat": True,
            "vest": True,
            "mask": True,
            "glasses": False,
            "fall_detection": True,
            "cell_phone": True,
            "sleeping": True,
            "unresponsive": True,
            "fire": True,
        },
        "apply_clahe": False,
    }

    response = client.post("/api/detect-yolo", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert "workers" in data
    assert "fire_hazard" in data
    assert "emergencies" in data
    assert "safety_alerts" in data
    assert "routine_violations" in data
