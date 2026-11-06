"""
tests/test_startup_configs.py — Checkpoint 2 Configuration Tests.
Tests the 4 required flag and provider combinations.
"""
import os
import pytest
from icsi.ai_layer.providers import get_vision_provider, GroqProvider, NoneProvider
from icsi.ai_layer.verifier import verify_incident
from icsi.narration_hooks import apply_narration_hooks, is_narration_enabled, is_ai_layer_enabled


def test_config_1_all_flags_off(monkeypatch):
    monkeypatch.setenv("ICSI_NARRATION_ENABLED", "false")
    monkeypatch.setenv("ICSI_AI_LAYER_ENABLED", "false")
    assert not is_narration_enabled()
    assert not is_ai_layer_enabled()
    workers = [{"worker_id": "W-01"}]
    emergencies = [{"incident_id": "INC-01"}]
    apply_narration_hooks(workers, emergencies, [], [])
    assert "activity_label" not in workers[0]
    assert "narration" not in emergencies[0]
    assert "ai_verdict" not in emergencies[0]


def test_config_2_narration_only(monkeypatch):
    monkeypatch.setenv("ICSI_NARRATION_ENABLED", "true")
    monkeypatch.setenv("ICSI_AI_LAYER_ENABLED", "false")
    assert is_narration_enabled()
    assert not is_ai_layer_enabled()
    workers = [{"worker_id": "W-01", "pose_data": {"torso_angle_deg": 10.0}}]
    emergencies = [{"incident_id": "INC-01", "type": "FALL", "zone": "Zone A"}]
    apply_narration_hooks(workers, emergencies, [], [])
    assert workers[0].get("activity_label") == "standing"
    assert "narration" in emergencies[0]
    assert "ai_verdict" not in emergencies[0]


def test_config_3_narration_plus_ai_provider_none(monkeypatch):
    monkeypatch.setenv("ICSI_NARRATION_ENABLED", "true")
    monkeypatch.setenv("ICSI_AI_LAYER_ENABLED", "true")
    monkeypatch.setenv("ICSI_AI_PROVIDER", "none")
    p = get_vision_provider()
    assert isinstance(p, NoneProvider)
    res = verify_incident({"incident_id": "INC-02", "type": "CELL_PHONE_USE"}, provider=p)
    assert res["verdict"] == "uncertain"
    assert res["model"] == "none"


def test_config_4_ai_groq_no_key_degrades(monkeypatch):
    monkeypatch.setenv("ICSI_NARRATION_ENABLED", "true")
    monkeypatch.setenv("ICSI_AI_LAYER_ENABLED", "true")
    monkeypatch.setenv("ICSI_AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    p = get_vision_provider("groq")
    assert isinstance(p, GroqProvider)
    res = verify_incident({"incident_id": "INC-03", "type": "FALL", "severity_level": 3}, provider=p)
    assert res["verdict"] == "uncertain"
    assert "GROQ_API_KEY not configured" in res["reason"]

