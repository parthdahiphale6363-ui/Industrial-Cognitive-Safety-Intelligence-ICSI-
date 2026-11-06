"""
tests/test_ai_layer_phase2.py — Phase 2 Unit Tests.

Covers mocked providers, schema validation, bad JSON handling, guard behavior,
circuit breaker open/close, daily cap, Level 3 suppression prevention,
privacy edge blurring, and metric calculation with empty/sample data.
"""
import base64
import os
import tempfile
import numpy as np
import pytest

from icsi.ai_layer.guard import apply_guardrails
from icsi.ai_layer.metrics import compute_metrics
from icsi.ai_layer.privacy import anonymize_worker_image
from icsi.ai_layer.providers import GroqProvider, NoneProvider, VisionProvider
from icsi.ai_layer.queue_worker import CircuitBreaker, DailyCapTracker, VerificationQueueWorker
from icsi.ai_layer.verifier import _validate_schema, verify_incident
from icsi.feedback_store import FeedbackStore


class MockProvider(VisionProvider):
    """Custom mock provider returning preset responses."""

    def __init__(self, response: dict):
        self.response = response
        self.model = "mock-vision-v1"

    def describe(self, keyframes, facts, prompt, timeout=8.0):
        return self.response


def test_schema_validation_valid():
    raw = {
        "verdict": "confirmed",
        "activity": "walking",
        "ppe_visible": ["hardhat", "vest"],
        "confidence": 0.88,
        "reason": "Clear view of worker walking with gear",
    }
    fallback = {"model": "test", "prompt_version": "v1.0"}
    res = _validate_schema(raw, fallback)
    assert res["verdict"] == "confirmed"
    assert res["activity"] == "walking"
    assert res["ppe_visible"] == ["hardhat", "vest"]
    assert res["confidence"] == 0.88


def test_schema_validation_bad_json():
    # Non-dictionary or missing fields
    fallback = {"model": "test", "prompt_version": "v1.0"}
    res1 = _validate_schema("not a dict", fallback)
    assert res1["verdict"] == "uncertain"

    # Out of range confidence and invalid verdict
    res2 = _validate_schema({"verdict": "nonsense", "confidence": 99.0}, fallback)
    assert res2["verdict"] == "uncertain"
    assert res2["confidence"] == 1.0  # clamped


def test_guard_level3_never_suppressed():
    # HARD RULE: Level 3 emergencies must NEVER be suppressed, delayed, or downgraded
    incident = {
        "incident_id": "INC-EMERGENCY-01",
        "severity_level": 3,
        "severity": "EMERGENCY",
        "type": "FALL",
    }
    ai_raw = {
        "verdict": "rejected",  # Model wrongly claims it's not a fall
        "reason": "I think the worker is just resting",
    }
    guarded = apply_guardrails(ai_raw, {}, incident)
    assert guarded["verdict"] == "uncertain"  # Rejection VETOED
    assert "level3_rejection_vetoed" in guarded["guard_flags"]
    assert "[GUARD: Level 3 emergency rejection prohibited]" in guarded["reason"]


def test_guard_ppe_conflict_downgrades():
    incident = {
        "incident_id": "INC-02",
        "severity_level": 1,
        "missing_ppe": ["hardhat"],
    }
    ai_raw = {
        "verdict": "confirmed",
        "ppe_visible": ["hardhat"],  # Model claims hardhat is visible when telemetry flagged it missing
        "reason": "Hardhat visible",
    }
    guarded = apply_guardrails(ai_raw, {"missing_ppe": ["hardhat"]}, incident)
    assert guarded["verdict"] == "uncertain"
    assert any("ppe_conflict" in flag for flag in guarded["guard_flags"])


def test_circuit_breaker_open_and_close():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.2)
    assert cb.can_attempt() is True

    cb.record_failure()
    cb.record_failure()
    assert cb.can_attempt() is True

    cb.record_failure()  # 3rd failure -> OPENS
    assert cb.is_open is True
    assert cb.can_attempt() is False

    # Wait for recovery timeout
    import time
    time.sleep(0.25)
    assert cb.can_attempt() is True  # Cooldown elapsed -> half-open retry

    cb.record_success()
    assert cb.is_open is False
    assert cb.failure_count == 0


def test_daily_cap_exceeded():
    cap = DailyCapTracker(daily_cap=3)
    assert cap.can_call() is True
    cap.increment()
    cap.increment()
    cap.increment()
    assert cap.can_call() is False


def test_privacy_blurring_valid_frame():
    # Create synthetic test frame (100x100 RGB)
    frame = np.full((100, 100, 3), 180, dtype=np.uint8)
    bbox = [10, 10, 80, 80]
    anon_b64 = anonymize_worker_image(frame, worker_bbox=bbox)
    assert anon_b64 is not None
    assert isinstance(anon_b64, str)
    assert len(anon_b64) > 50


def test_privacy_blurring_corrupt_input_blocks():
    # Corrupt or invalid image must return None
    assert anonymize_worker_image(None) is None
    assert anonymize_worker_image("not-a-valid-base64-string-???") is None


def test_privacy_failure_blocks_cloud_transmission():
    # When anonymization fails, verify_incident must NOT transmit to provider and return uncertain
    mock_prov = MockProvider({"verdict": "confirmed"})
    mock_prov.endpoint = "https://api.groq.com/openai/v1"  # Mark as cloud

    incident = {"incident_id": "INC-03", "severity_level": 1}
    # Pass invalid corrupt frame
    res = verify_incident(incident, keyframes=["invalid_corrupt_data"], provider=mock_prov)
    assert res["verdict"] == "uncertain"
    assert "Privacy" in res["reason"]


def test_groq_provider_no_key_degrades(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    p = GroqProvider(api_key="")
    res = p.describe([], {}, "test prompt")
    assert res["verdict"] == "uncertain"
    assert "GROQ_API_KEY not configured" in res["reason"]


def test_none_provider():
    p = NoneProvider()
    res = p.describe([], {"activity_label": "standing"}, "prompt")
    assert res["verdict"] == "uncertain"
    assert res["model"] == "none"


def test_metrics_empty_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "m_test.db")
        store = FeedbackStore(db_path=db)
        metrics = compute_metrics(feedback_store=store)
        assert metrics["status"] == "SUCCESS"
        assert metrics["total_evaluated"] == 0
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0
        assert metrics["false_alarm_reduction_pct"] == 0.0


def test_metrics_sample_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "m_test2.db")
        store = FeedbackStore(db_path=db)

        # 1. TP: AI confirmed, Admin confirmed
        store.add_feedback("INC-TP", "confirmed")
        # 2. FP: AI confirmed, Admin false_alarm
        store.add_feedback("INC-FP", "false_alarm")
        # 3. TN: AI rejected, Admin false_alarm
        store.add_feedback("INC-TN", "false_alarm")

        class MockWorker:
            def get_result(self, inc_id):
                if inc_id == "INC-TP":
                    return {"verdict": "confirmed"}
                if inc_id == "INC-FP":
                    return {"verdict": "confirmed"}
                if inc_id == "INC-TN":
                    return {"verdict": "rejected"}
                return None

        metrics = compute_metrics(feedback_store=store, queue_worker=MockWorker())
        assert metrics["total_evaluated"] == 3
        # Precision: TP / (TP + FP) = 1 / (1 + 1) = 0.5
        assert metrics["precision"] == 0.5
        # Recall: TP / (TP + FN) = 1 / (1 + 0) = 1.0
        assert metrics["recall"] == 1.0
        # False alarm reduction: TN / (FP + TN) = 1 / (1 + 1) = 50.0%
        assert metrics["false_alarm_reduction_pct"] == 50.0

