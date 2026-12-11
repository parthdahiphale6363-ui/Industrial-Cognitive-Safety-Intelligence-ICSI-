"""Vision-model sleep confirmation for live streams (icsi/vision_confirm.py)."""
import numpy as np

from icsi.vision_confirm import VisionConfirmer

IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)
BOX = [200.0, 100.0, 400.0, 460.0]
STILL = [0.005, 0.006, 0.004, 0.005]
MOVING = [0.08, 0.10, 0.09, 0.07]


def _answers(*states):
    seq = list(states)

    def ask(_crop):
        state = seq.pop(0) if seq else "AWAKE"
        return {"status": "SUCCESS", "data": {
            "state": state, "eyes_closed": state == "ASLEEP", "looking_at_device": state == "PHONE",
            "confidence": 0.9, "reason": "test"}}
    return ask


def _run(vc, seconds, motion=STILL, is_down=False, step=0.25, start=100.0):
    events = []
    t = start
    while t < start + seconds:
        events += vc.observe("live", "W-001", t, IMAGE, BOX, motion, is_down)
        t += step
    return events


def test_two_asleep_answers_raise_sleeping():
    vc = VisionConfirmer(ask=_answers("ASLEEP", "ASLEEP"), inline=True)
    events = _run(vc, 14.0)
    assert [e["type"] for e in events] == ["POSSIBLE_SLEEPING"]
    assert "Vision model" in events[0]["evidence_notes"][0]


def test_single_asleep_answer_is_not_enough():
    vc = VisionConfirmer(ask=_answers("ASLEEP", "AWAKE", "ASLEEP", "AWAKE"), inline=True)
    assert _run(vc, 20.0) == []


def test_looking_at_phone_is_not_sleep():
    vc = VisionConfirmer(ask=_answers("PHONE", "PHONE", "PHONE"), inline=True)
    assert _run(vc, 16.0) == []


def test_moving_person_is_never_sent():
    calls = []

    def ask(crop):
        calls.append(crop)
        return {"status": "SUCCESS", "data": {"state": "ASLEEP", "eyes_closed": True, "confidence": 0.9}}
    vc = VisionConfirmer(ask=ask, inline=True)
    assert _run(vc, 20.0, motion=MOVING) == []
    assert calls == []


def test_person_on_the_floor_is_left_to_the_fall_rules():
    vc = VisionConfirmer(ask=_answers("ASLEEP", "ASLEEP"), inline=True)
    assert _run(vc, 14.0, is_down=True) == []


def test_model_error_is_ignored():
    def ask(_crop):
        raise RuntimeError("model offline")
    vc = VisionConfirmer(ask=ask, inline=True)
    assert _run(vc, 14.0) == []


def test_only_local_model_is_used(monkeypatch):
    monkeypatch.setenv("ICSI_VISION_CONFIRM", "1")
    monkeypatch.setenv("ICSI_AI_PROVIDER", "ollama")
    assert VisionConfirmer.available() is True
    monkeypatch.setenv("ICSI_AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert VisionConfirmer.available() is False
    monkeypatch.setenv("ICSI_AI_PROVIDER", "ollama")
    monkeypatch.setenv("ICSI_VISION_CONFIRM", "0")
    assert VisionConfirmer.available() is False
