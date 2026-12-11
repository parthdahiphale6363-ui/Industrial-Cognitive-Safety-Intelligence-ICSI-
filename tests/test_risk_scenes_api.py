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
from icsi.yolo_detector import get_detector


def _flame_frame(rng, h=240, w=320, cx=160, cy=150):
    """Procedural flickering flame: red outer, orange body, near-white core; shape jitters each frame."""
    import cv2
    img = np.full((h, w, 3), 45, np.uint8)
    for color, r in (((10, 50, 210), 55), ((20, 140, 250), 38), ((200, 245, 255), 16)):
        for _ in range(4):
            rr = int(r * rng.uniform(0.6, 1.25))
            ox, oy = rng.integers(-9, 10, 2)
            cv2.ellipse(img, (cx + int(ox), cy + int(oy) - rr // 3), (max(3, rr // 2), rr), 0, 0, 360, color, -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def _static_orange_frame(h=240, w=320):
    img = np.full((h, w, 3), 45, np.uint8)
    img[80:160, 100:200] = [20, 120, 240]  # BGR orange, like a hi-vis vest or painted machine
    return img


def test_fire_detector_flame_detection():
    from icsi.fire_detector import FireDetector
    detector = FireDetector()

    # Black canvas - no fire
    res_black = detector.detect(np.zeros((200, 200, 3), dtype=np.uint8), stream_id="black")
    assert res_black["has_fire"] is False
    assert len(res_black["bboxes"]) == 0

    # Flickering flame is confirmed once it has burned ~1 s (frames 0.2 s apart without
    # timestamps: flicker history + CONFIRM_SPAN_S) and stays confirmed
    rng = np.random.default_rng(0)
    results = [detector.detect(_flame_frame(rng), stream_id="flame") for _ in range(12)]
    first = next(i for i, r in enumerate(results) if r["has_fire"])
    assert first <= 10
    assert all(r["has_fire"] for r in results[first:])
    confirmed = results[-1]
    assert confirmed["confidence"] >= 0.65
    assert confirmed["hazard_type"] == "FLAME"
    assert len(results[first]["bboxes"]) > 0


def test_fire_detector_ignores_static_flame_coloured_objects():
    """Orange/red PPE, machinery and warning paint never flicker: no fire, even on a panning camera."""
    import cv2
    from icsi.fire_detector import FireDetector
    detector = FireDetector()

    assert not any(detector.detect(_static_orange_frame(), stream_id="orange")["has_fire"] for _ in range(12))

    helmet = np.full((240, 320, 3), 60, np.uint8)
    cv2.ellipse(helmet, (160, 120), (50, 35), 0, 180, 360, (20, 30, 230), -1)
    cv2.circle(helmet, (145, 100), 6, (235, 240, 255), -1)  # specular highlight
    assert not any(detector.detect(helmet, stream_id="helmet")["has_fire"] for _ in range(12))

    wide = np.full((240, 520, 3), 45, np.uint8)
    wide[80:160, 200:300] = [20, 120, 240]
    assert not any(detector.detect(wide[:, i * 15:i * 15 + 320].copy(), stream_id="pan")["has_fire"] for i in range(12))


def test_fire_detector_state_is_per_stream():
    from icsi.fire_detector import FireDetector
    detector = FireDetector()
    rng = np.random.default_rng(1)
    for _ in range(8):
        detector.detect(_flame_frame(rng), stream_id="cam-fire")
    assert detector.detect(_flame_frame(rng), stream_id="cam-fire")["has_fire"] is True
    assert detector.detect(_static_orange_frame(), stream_id="cam-other")["has_fire"] is False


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
    from icsi.incident_engine import IncidentEngine
    engine = IncidentEngine()
    get_fire_detector().reset("Fire Test Zone")

    mock_workers = [
        {
            "worker_id": "W-901",
            "bbox": [250.0, 20.0, 310.0, 140.0],
            "confidence": 0.88,
            "compliant": True,
            "missing_ppe": [],
            "ppe_status": {"hardhat": {"detected": True}},
        }
    ]

    rng = np.random.default_rng(2)
    res = {}
    for i in range(10):
        res = engine.process_frame_workers(
            image=_flame_frame(rng),
            tracked_workers=[dict(w) for w in mock_workers],
            zone="Fire Test Zone",
            frame_id=i,
            timestamp=1000.0 + i * 0.2,
        )

    assert "processed_workers" in res
    assert len(res["processed_workers"]) == 1
    worker = res["processed_workers"][0]

    assert "pose_data" in worker
    assert "behavior_events" in worker
    assert "risk_badges" in worker
    assert isinstance(worker["risk_badges"], list)

    # Flickering flame confirmed and escalated to active emergencies
    assert "fire_hazard" in res
    assert res["fire_hazard"].get("has_fire") is True
    fire_emergencies = [e for e in res["active_emergencies"] if e.get("type") == "FIRE_HAZARD"]
    assert len(fire_emergencies) >= 1

    # Disabling the fire rule turns fire detection off
    off = engine.process_frame_workers(
        image=_flame_frame(rng), tracked_workers=[dict(w) for w in mock_workers],
        zone="Fire Test Zone", frame_id=99, timestamp=1003.0, rules={"fire": False},
    )
    assert off["fire_hazard"]["has_fire"] is False
    assert not [e for e in off["active_emergencies"] if e.get("type") == "FIRE_HAZARD"]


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


def test_fire_confirmation_is_time_based_not_frame_based():
    """At 10 fps a sustained flame confirms, but a flame-like burst shorter than a second does not."""
    from icsi.fire_detector import FireDetector
    rng = np.random.default_rng(2)
    detector = FireDetector()
    dark = np.full((240, 320, 3), 40, np.uint8)
    # 0.6 s of flicker (6 frames at 10 fps) between static frames: like a lit patch briefly occluded
    seq = [dark] * 5 + [_flame_frame(rng) for _ in range(6)] + [dark] * 10
    results = [detector.detect(f, stream_id="burst", timestamp=100.0 + i * 0.1) for i, f in enumerate(seq)]
    assert not any(r["has_fire"] for r in results)

    results = [detector.detect(_flame_frame(rng), stream_id="sustained", timestamp=200.0 + i * 0.1) for i in range(25)]
    first = next(i for i, r in enumerate(results) if r["has_fire"])
    assert 0.9 <= first * 0.1 <= 1.6           # confirmed after about a second of burning
    assert all(r["has_fire"] for r in results[first:])
