"""
tests/test_events.py — Phase 1 unit and integration tests.

All tests use an in-memory SQLite DB (sqlite:///:memory:) — no file on disk.

Test groups
-----------
Hash chain       : test_hash_chain_integrity, test_hash_chain_tamper_detected
TTC geometry     : test_ttc_approaching, test_ttc_not_approaching, test_ttc_stationary
PET geometry     : test_pet_no_conflict, test_pet_conflict
Query filters    : test_query_filter_by_type, test_query_filter_by_zone,
                   test_query_filter_by_time_range, test_query_filter_by_track_id
Scene-at-t       : test_scene_at_t_found, test_scene_at_t_not_found
Event schema     : test_event_create_has_required_fields
Scene export     : test_build_scene_frame_entities, test_build_scene_frame_relations
"""
from __future__ import annotations

import json
import math
import sys
import os
import time

import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from icsi.events.store import EventStore
from icsi.events.query import compute_ttc, compute_pet
from icsi.events.scene_export import build_scene_frame, detect_violations_from_workers


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store():
    """In-memory SQLite EventStore — isolated per test."""
    return EventStore("sqlite:///:memory:")


def _make_event(store: EventStore, **kwargs) -> dict:
    """Helper: create a minimal event with required fields."""
    defaults = {
        "event_type": "PPE_VIOLATION",
        "start_t": time.time(),
        "zone": "Zone-A",
        "severity": "HIGH",
        "confidence": 0.85,
        "source": "yolo",
    }
    defaults.update(kwargs)
    return store.create_event(defaults)


# ---------------------------------------------------------------------------
# Hash chain tests
# ---------------------------------------------------------------------------

class TestHashChain:
    def test_hash_chain_integrity(self, store):
        """5 events → verify_chain() must return ok=True."""
        for i in range(5):
            _make_event(store, start_t=float(i))

        result = store.verify_chain()
        assert result["ok"] is True, f"Chain should be intact: {result}"
        assert result["checked"] == 5
        assert result["first_tampered_id"] is None

    def test_hash_chain_intact_when_clock_does_not_advance(self, store, monkeypatch):
        """Events raised within one clock tick must still chain in a strict order."""
        import icsi.events.store as store_mod
        monkeypatch.setattr(store_mod.time, "time", lambda: 1_700_000_000.0)
        for i in range(6):
            _make_event(store, start_t=float(i))
        result = store.verify_chain()
        assert result["ok"] is True, result
        assert result["checked"] == 6

    def test_hash_chain_tamper_detected(self, store):
        """
        Create 5 events, tamper with event 3's severity field WITHOUT
        updating its hash, then verify_chain() must detect it.
        """
        events = [_make_event(store, start_t=float(i)) for i in range(5)]
        tampered_id = events[2]["id"]

        # Directly mutate the DB row (bypassing hash update)
        store._tamper_event_for_testing(tampered_id, new_severity="FAKED")

        result = store.verify_chain()
        assert result["ok"] is False, "Chain should be broken after tampering."
        assert result["first_tampered_id"] == tampered_id, (
            f"Expected tampered id {tampered_id}, got {result['first_tampered_id']}"
        )

    def test_genesis_first_event(self, store):
        """First event's prev_hash must be the literal string 'GENESIS'."""
        ev = _make_event(store)
        assert ev["prev_hash"] == "GENESIS", (
            f"First event's prev_hash should be 'GENESIS', got: {ev['prev_hash']}"
        )

    def test_chain_linkage_sequential(self, store):
        """Each event's prev_hash must equal the previous event's content_hash."""
        events = [_make_event(store, start_t=float(i)) for i in range(3)]
        # Re-fetch to get the persisted values
        e0 = store.get_event(events[0]["id"])
        e1 = store.get_event(events[1]["id"])
        e2 = store.get_event(events[2]["id"])

        assert e1["prev_hash"] == e0["content_hash"], "e1.prev_hash != e0.content_hash"
        assert e2["prev_hash"] == e1["content_hash"], "e2.prev_hash != e1.content_hash"

    def test_empty_chain_is_ok(self, store):
        """verify_chain() on empty store returns ok=True, checked=0."""
        result = store.verify_chain()
        assert result["ok"] is True
        assert result["checked"] == 0


# ---------------------------------------------------------------------------
# TTC geometry tests
# ---------------------------------------------------------------------------

class TestTTC:
    def test_ttc_approaching(self):
        """
        Two entities approaching head-on at 10 px/frame, 100 px apart.
        Expected TTC = 100 / (10 + 10) ... using formula: TTC = dot(r, v_rel) / |v_rel|²
        r = (100, 0), v_rel = (10-(-10), 0-0) = (20, 0)
        dot = 100*20 = 2000, |v_rel|² = 400
        TTC = 2000/400 = 5 frames
        """
        pos_a = (0.0, 0.0)
        vel_a = (10.0, 0.0)    # moving right
        pos_b = (100.0, 0.0)
        vel_b = (-10.0, 0.0)   # moving left (toward A)

        result = compute_ttc(pos_a, vel_a, pos_b, vel_b)
        assert result["approaching"] is True
        assert result["ttc_frames"] is not None
        assert abs(result["ttc_frames"] - 5.0) < 1e-4, (
            f"Expected TTC=5.0 frames, got {result['ttc_frames']}"
        )
        assert result["calibration"] == "uncalibrated"

    def test_ttc_not_approaching(self):
        """Entities moving apart → approaching=False, ttc_frames=None."""
        pos_a = (0.0, 0.0)
        vel_a = (-5.0, 0.0)    # moving left (away from B)
        pos_b = (100.0, 0.0)
        vel_b = (5.0, 0.0)     # moving right (away from A)

        result = compute_ttc(pos_a, vel_a, pos_b, vel_b)
        assert result["approaching"] is False
        assert result["ttc_frames"] is None

    def test_ttc_stationary(self):
        """Both entities stationary → approaching=False."""
        result = compute_ttc((0.0, 0.0), (0.0, 0.0), (50.0, 50.0), (0.0, 0.0))
        assert result["approaching"] is False
        assert result["ttc_frames"] is None

    def test_ttc_distance_px(self):
        """distance_px should be the Euclidean distance between centroids."""
        result = compute_ttc((0.0, 0.0), (1.0, 0.0), (30.0, 40.0), (0.0, 0.0))
        expected_dist = math.sqrt(30**2 + 40**2)
        assert abs(result["distance_px"] - expected_dist) < 0.01

    def test_ttc_diagonal_approach(self):
        """
        Diagonal approach: r=(3,4), v_rel=(3,4), |r|=5
        dot(r,v_rel)=3*3+4*4=25, |v_rel|²=25 → TTC=1 frame
        """
        result = compute_ttc((0.0, 0.0), (3.0, 4.0), (3.0, 4.0), (0.0, 0.0))
        assert result["approaching"] is True
        assert abs(result["ttc_frames"] - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# PET geometry tests
# ---------------------------------------------------------------------------

class TestPET:
    def test_pet_no_conflict(self):
        """
        A exits zone at t=5.0, B enters zone at t=8.0 → PET=3.0s, no conflict.
        """
        result = compute_pet(zone_exit_t_a=5.0, zone_entry_t_b=8.0)
        assert abs(result["pet_seconds"] - 3.0) < 1e-6
        assert result["conflict"] is False
        assert result["calibration"] == "uncalibrated"

    def test_pet_conflict(self):
        """
        A exits zone at t=10.0, B enters zone at t=8.0 → PET=-2.0s, conflict.
        """
        result = compute_pet(zone_exit_t_a=10.0, zone_entry_t_b=8.0)
        assert abs(result["pet_seconds"] - (-2.0)) < 1e-6
        assert result["conflict"] is True

    def test_pet_simultaneous(self):
        """PET=0: B enters exactly when A exits → conflict."""
        result = compute_pet(zone_exit_t_a=5.0, zone_entry_t_b=5.0)
        assert result["pet_seconds"] == 0.0
        assert result["conflict"] is True


# ---------------------------------------------------------------------------
# Event query filter tests
# ---------------------------------------------------------------------------

class TestQueryFilters:
    def test_query_filter_by_type(self, store):
        """Filter events by event_type."""
        _make_event(store, event_type="PPE_VIOLATION", start_t=1.0)
        _make_event(store, event_type="FALL", start_t=2.0)
        _make_event(store, event_type="PPE_VIOLATION", start_t=3.0)

        results = store.query_events(event_type="PPE_VIOLATION")
        assert len(results) == 2
        assert all(e["event_type"] == "PPE_VIOLATION" for e in results)

        results2 = store.query_events(event_type="FALL")
        assert len(results2) == 1
        assert results2[0]["event_type"] == "FALL"

    def test_query_filter_by_zone(self, store):
        """Filter events by zone."""
        _make_event(store, zone="Zone-A", start_t=1.0)
        _make_event(store, zone="Zone-B", start_t=2.0)
        _make_event(store, zone="Zone-A", start_t=3.0)

        results = store.query_events(zone="Zone-A")
        assert len(results) == 2
        assert all(e["zone"] == "Zone-A" for e in results)

    def test_query_filter_by_time_range(self, store):
        """Filter events by t_start and t_end."""
        _make_event(store, start_t=10.0)
        _make_event(store, start_t=20.0)
        _make_event(store, start_t=30.0)

        results = store.query_events(t_start=15.0, t_end=25.0)
        assert len(results) == 1
        assert results[0]["start_t"] == 20.0

    def test_query_filter_by_track_id(self, store):
        """Filter events that include a specific track_id."""
        store.create_event({
            "event_type": "PPE_VIOLATION",
            "start_t": 1.0,
            "track_ids": ["W-001", "W-002"],
        })
        store.create_event({
            "event_type": "PPE_VIOLATION",
            "start_t": 2.0,
            "track_ids": ["W-003"],
        })

        results = store.query_events(track_id="W-001")
        assert len(results) == 1
        assert "W-001" in results[0]["track_ids"]

        results_miss = store.query_events(track_id="W-999")
        assert len(results_miss) == 0

    def test_query_no_filter_returns_all(self, store):
        """No filters should return all events (up to limit)."""
        for i in range(5):
            _make_event(store, start_t=float(i))
        results = store.query_events(limit=10)
        assert len(results) == 5


# ---------------------------------------------------------------------------
# Scene-at-t test
# ---------------------------------------------------------------------------

class TestSceneAtT:
    def test_scene_at_t_found(self, store):
        """Insert 3 frames; query at middle timestamp returns correct entities."""
        video = store.create_video({"filename": "test.mp4"})
        vid_id = video["id"]

        entities_1 = json.dumps([{"id": "W-001", "class": "person"}])
        entities_2 = json.dumps([{"id": "W-001", "class": "person"}, {"id": "W-002", "class": "person"}])
        entities_3 = json.dumps([{"id": "W-003", "class": "person"}])

        store.ingest_frame({"video_id": vid_id, "timestamp_s": 5.0,
                            "entities_json": entities_1, "relations_json": "[]"})
        store.ingest_frame({"video_id": vid_id, "timestamp_s": 10.0,
                            "entities_json": entities_2, "relations_json": "[]"})
        store.ingest_frame({"video_id": vid_id, "timestamp_s": 15.0,
                            "entities_json": entities_3, "relations_json": "[]"})

        frame = store.get_scene_at(vid_id, timestamp_s=10.0, tolerance_s=1.0)
        assert frame is not None
        assert len(frame["entities"]) == 2, f"Expected 2 entities at t=10, got {len(frame['entities'])}"

    def test_scene_at_t_not_found(self, store):
        """Query outside tolerance returns None."""
        video = store.create_video({"filename": "test.mp4"})
        vid_id = video["id"]
        store.ingest_frame({"video_id": vid_id, "timestamp_s": 5.0,
                            "entities_json": "[]", "relations_json": "[]"})

        frame = store.get_scene_at(vid_id, timestamp_s=100.0, tolerance_s=0.5)
        assert frame is None


# ---------------------------------------------------------------------------
# Event schema fields test
# ---------------------------------------------------------------------------

class TestEventFields:
    REQUIRED_FIELDS = [
        "id", "video_id", "event_type", "start_t", "end_t",
        "track_ids", "zone", "severity", "confidence",
        "evidence_clip_path", "keyframe_path", "source",
        "content_hash", "prev_hash", "created_at",
    ]

    def test_event_create_has_required_fields(self, store):
        """Created event must contain all required schema fields."""
        ev = store.create_event({
            "event_type": "PPE_VIOLATION",
            "start_t": 1.0,
            "track_ids": ["W-001"],
            "zone": "Zone-A",
            "severity": "HIGH",
        })
        # get_event re-fetches from DB for a clean dict
        fetched = store.get_event(ev["id"])
        missing = [f for f in self.REQUIRED_FIELDS if f not in fetched]
        assert not missing, f"Missing fields in event: {missing}"

    def test_event_content_hash_is_sha256(self, store):
        """content_hash must be a 64-character hex string (SHA-256)."""
        ev = _make_event(store)
        assert isinstance(ev["content_hash"], str)
        assert len(ev["content_hash"]) == 64
        assert all(c in "0123456789abcdef" for c in ev["content_hash"])


# ---------------------------------------------------------------------------
# Scene export tests
# ---------------------------------------------------------------------------

class TestSceneExport:
    def _make_worker(self, worker_id="W-001", compliant=True, missing_ppe=None):
        return {
            "worker_id": worker_id,
            "track_id": 1,
            "bbox": [10.0, 20.0, 110.0, 220.0],
            "bbox_xywh": [60.0, 120.0, 100.0, 200.0],
            "confidence": 0.92,
            "velocity": [1.5, 0.3],
            "ppe_status": {},
            "missing_ppe": missing_ppe or [],
            "compliant": compliant,
            "risk_level": "LOW" if compliant else "HIGH",
            "state": "confirmed",
            "compliance_score": 100.0 if compliant else 50.0,
        }

    def test_build_scene_frame_entities(self):
        """build_scene_frame converts 2 workers into 2 entity dicts."""
        workers = [self._make_worker("W-001"), self._make_worker("W-002")]
        frame = build_scene_frame(workers, timestamp_s=5.0)

        entities = json.loads(frame["entities_json"])
        assert len(entities) == 2
        ids = {e["id"] for e in entities}
        assert "W-001" in ids
        assert "W-002" in ids
        # All position_m must be None (uncalibrated)
        assert all(e["position_m"] is None for e in entities)
        assert all(e["calibration"] == "uncalibrated" for e in entities)

    def test_build_scene_frame_relations(self):
        """
        Two workers within 200 px of each other → 1 relation produced.
        Workers at (60,120) and (160,120) → distance=100 px < threshold=200.
        """
        w1 = self._make_worker("W-001")
        w2 = self._make_worker("W-002")
        w2["bbox_xywh"] = [160.0, 120.0, 100.0, 200.0]  # centroid 100px to the right

        frame = build_scene_frame([w1, w2], timestamp_s=1.0, proximity_threshold_px=200.0)
        relations = json.loads(frame["relations_json"])
        assert len(relations) == 1, f"Expected 1 relation, got {len(relations)}"
        assert relations[0]["distance_px"] == pytest.approx(100.0, abs=1.0)

    def test_detect_violations_from_workers(self):
        """Workers with missing_ppe generate violation event dicts."""
        workers = [
            self._make_worker("W-001", compliant=False, missing_ppe=["NO-HardHat"]),
            self._make_worker("W-002", compliant=True, missing_ppe=[]),
        ]
        events = detect_violations_from_workers(workers, timestamp_s=5.0)
        assert len(events) == 1
        assert events[0]["event_type"] == "PPE_VIOLATION"
        assert "W-001" in events[0]["track_ids"]

    def test_no_violations_from_compliant_workers(self):
        """All compliant workers → no events."""
        workers = [self._make_worker("W-001"), self._make_worker("W-002")]
        events = detect_violations_from_workers(workers, timestamp_s=5.0)
        assert events == []


class TestPPEViolationEpisodes:
    @staticmethod
    def _w(wid, missing, risk="HIGH"):
        return {"worker_id": wid, "missing_ppe": missing, "risk_level": risk, "confidence": 0.8}

    def test_one_event_per_continuous_violation(self):
        from icsi.events.scene_export import PPEViolationEpisodes
        ep = PPEViolationEpisodes(video_id="v1")
        out = []
        for i in range(20):                       # 4 s non-compliant
            out += ep.update([self._w("W-001", ["NO-Hardhat"])], i * 0.2)
        out += ep.update([self._w("W-001", [])], 4.0)   # compliant again
        assert out == []                                  # within the gap: still open
        out += ep.update([self._w("W-001", [])], 6.0)
        assert len(out) == 1
        assert out[0]["start_t"] == 0.0 and abs(out[0]["end_t"] - 3.8) < 1e-9
        assert "NO-Hardhat" in out[0]["description"]

    def test_items_merge_and_flush_at_end(self):
        from icsi.events.scene_export import PPEViolationEpisodes
        ep = PPEViolationEpisodes()
        ep.update([self._w("W-1", ["NO-Hardhat"], "MEDIUM")], 0.0)
        ep.update([self._w("W-1", ["NO-Mask"], "HIGH")], 0.2)
        out = ep.flush()
        assert len(out) == 1
        assert out[0]["severity"] == "HIGH"
        assert "NO-Hardhat" in out[0]["description"] and "NO-Mask" in out[0]["description"]

    def test_episode_closes_after_worker_leaves(self):
        from icsi.events.scene_export import PPEViolationEpisodes
        ep = PPEViolationEpisodes(max_gap_s=2.0)
        ep.update([self._w("W-1", ["NO-Vest"])], 0.0)
        ep.update([self._w("W-1", ["NO-Vest"])], 0.2)
        assert ep.update([], 1.0) == []           # brief occlusion: still open
        closed = ep.update([], 2.5)
        assert len(closed) == 1 and closed[0]["end_t"] == 0.2

    def test_detector_flicker_does_not_split_episode(self):
        from icsi.events.scene_export import PPEViolationEpisodes
        ep = PPEViolationEpisodes()
        out = []
        for i, missing in enumerate([["NO-Hardhat"]] * 5 + [[]] + [["NO-Hardhat"]] * 5):
            out += ep.update([self._w("W-1", missing)], i * 0.2)
        out += ep.flush()
        assert len(out) == 1 and out[0]["start_t"] == 0.0 and abs(out[0]["end_t"] - 2.0) < 1e-9

    def test_single_frame_blip_is_dropped(self):
        from icsi.events.scene_export import PPEViolationEpisodes
        ep = PPEViolationEpisodes()
        ep.update([self._w("W-9", ["NO-Vest"])], 0.0)
        assert ep.flush() == []
