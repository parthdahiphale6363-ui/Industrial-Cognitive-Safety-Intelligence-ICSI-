"""
tests/test_narration_phase1.py — Phase 1 Unit Tests.
Covers narration_engine, activity_labeler, feedback_store using sample dicts only (no camera or model).
"""
import os
import tempfile
import pytest

from icsi.narration_engine import build_narration
from icsi.activity_labeler import (
    label_activity,
    STANDING,
    WALKING,
    BENDING,
    CROUCHING,
    LYING,
    STILL,
    UNKNOWN,
)
from icsi.feedback_store import FeedbackStore


def test_narration_fall_incident():
    incident = {
        "timestamp": 1700000000.0,
        "zone": "Zone B",
        "worker_id": "W-003",
        "type": "FALL",
        "severity_level": 3,
        "pose_data": {"torso_angle_deg": 65.2},
        "evidence_notes": ["rapid downward drop and horizontal orientation"],
        "regulations": [{"content": "OSHA 1910.132 general PPE"}],
        "confidence": 0.95,
    }
    result = build_narration(incident)
    assert "text" in result
    assert "facts" in result
    text = result["text"]
    assert "Zone B" in text
    assert "W-003" in text
    assert "possible fall" in text
    assert "65.2°" in text
    assert "Level 3" in text
    assert "OSHA 1910.132" in text
    assert result["facts"]["worker_id"] == "W-003"
    assert result["facts"]["torso_angle_deg"] == 65.2


def test_narration_empty_incident():
    result = build_narration({})
    assert result["text"] == ""
    assert result["facts"] == {}


def test_narration_no_invented_facts():
    # If no regulations or pose_data provided, they must not appear
    incident = {
        "worker_id": "W-001",
        "type": "CELL_PHONE_USE",
        "zone": "Gate 1",
    }
    result = build_narration(incident)
    text = result["text"]
    assert "W-001" in text
    assert "Gate 1" in text
    assert "OSHA" not in text
    assert "Torso angle" not in text
    assert "facts" in result
    assert "torso_angle_deg" not in result["facts"]


def test_activity_labeler_lying():
    # Horizontal posture
    state = {"torso_angle": 65.0, "aspect_ratio": 1.3, "h": 100.0, "is_horizontal": True}
    assert label_activity(state) == LYING


def test_activity_labeler_bending():
    state = {"torso_angle": 45.0, "aspect_ratio": 0.9, "h": 120.0, "is_horizontal": False}
    assert label_activity(state) == BENDING


def test_activity_labeler_standing():
    state = {"torso_angle": 12.0, "aspect_ratio": 0.45, "h": 200.0, "is_horizontal": False}
    assert label_activity(state) == STANDING


def test_activity_labeler_unknown_insufficient_data():
    state = {}
    assert label_activity(state) == UNKNOWN


def test_activity_labeler_motion_walking():
    state = {"torso_angle": 10.0, "aspect_ratio": 0.45, "h": 200.0, "cx": 250.0, "cy": 100.0}
    # 10 history frames with noticeable horizontal drift (> 0.08 * 200 = 16px)
    history = [
        {"cx": 200.0 + i * 5.0, "cy": 100.0, "h": 200.0} for i in range(10)
    ]
    assert label_activity(state, history=history) == WALKING


def test_activity_labeler_motion_still():
    state = {"torso_angle": 10.0, "aspect_ratio": 0.45, "h": 200.0, "cx": 200.5, "cy": 100.0}
    # 10 history frames with minimal drift (< 0.02 * 200 = 4px)
    history = [
        {"cx": 200.0 + (i % 2) * 0.5, "cy": 100.0, "h": 200.0} for i in range(10)
    ]
    assert label_activity(state, history=history) == STILL


def test_feedback_store_crud():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_feedback.db")
        store = FeedbackStore(db_path=db_path)

        # Add valid feedback
        res1 = store.add_feedback("INC-100-W1-FALL", "confirmed", zone="Zone A")
        assert res1["ok"] is True
        assert res1["id"] == 1

        res2 = store.add_feedback("INC-101-W2-PHONE", "false_alarm", zone="Zone B")
        assert res2["ok"] is True

        # Invalid label rejection
        res_inv = store.add_feedback("INC-102-W3-SLEEP", "invalid_label")
        assert res_inv["ok"] is False

        # Retrieval
        items = store.get_feedback("INC-100-W1-FALL")
        assert len(items) == 1
        assert items[0]["label"] == "confirmed"
        assert items[0]["zone"] == "Zone A"

        # Stats
        stats = store.get_stats()
        assert stats["confirmed"] == 1
        assert stats["false_alarm"] == 1
        assert stats["total"] == 2

        # Needs review
        review = store.get_needs_review()
        assert len(review) == 1
        assert review[0]["incident_id"] == "INC-101-W2-PHONE"


def test_admin_auth_and_feedback_routes(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from icsi.narration_routes import router, cache_incident

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    # 1. Unset ADMIN_TOKEN -> 403
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    r1 = client.get("/api/incidents/review")
    assert r1.status_code == 403

    # 2. Set ADMIN_TOKEN -> 401 if missing/wrong header
    monkeypatch.setenv("ADMIN_TOKEN", "secret123")
    r2 = client.get("/api/incidents/review")
    assert r2.status_code == 401
    r3 = client.get("/api/incidents/review", headers={"X-Admin-Token": "wrong"})
    assert r3.status_code == 401

    # 3. Valid token -> 200
    r4 = client.get("/api/incidents/review", headers={"X-Admin-Token": "secret123"})
    assert r4.status_code == 200

    # 4. Narration route
    cache_incident("INC-999-TEST", {"worker_id": "W-099", "zone": "Zone C", "type": "FALL"})
    r5 = client.get("/api/incidents/INC-999-TEST/narration")
    assert r5.status_code == 200
    assert "W-099" in r5.json()["text"]


def test_flags_off_no_extra_fields(monkeypatch):
    from icsi.narration_hooks import apply_narration_hooks
    monkeypatch.setenv("ICSI_NARRATION_ENABLED", "false")
    monkeypatch.setenv("ICSI_AI_LAYER_ENABLED", "false")
    workers = [{"worker_id": "W-001", "compliant": True}]
    emergencies = [{"incident_id": "INC-1", "type": "FALL"}]
    apply_narration_hooks(workers, emergencies, [], [])
    assert "activity_label" not in workers[0]
    assert "narration" not in emergencies[0]

