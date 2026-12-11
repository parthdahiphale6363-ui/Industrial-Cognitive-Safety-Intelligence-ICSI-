"""Per-stream detection state: clocks, seek restarts, isolation and per-tracker IDs."""
import time

from icsi.alert_cooldown import AlertCooldownManager
from icsi.streams import MAX_FORWARD_GAP_S, StreamContext, StreamRegistry
from icsi.tracker import ByteTracker


def _det(x, y, w=60, h=160, conf=0.9):
    return {"bbox": [x, y, x + w, y + h], "bbox_xywh": [x + w / 2, y + h / 2, w, h], "confidence": conf,
            "ppe_status": {}, "missing_ppe": [], "compliant": True}


def test_live_clock_uses_wall_time():
    ctx = StreamContext("cam")
    before = time.time()
    t = ctx.clock(None)
    assert before <= t <= time.time()
    assert ctx.restarted is False


def test_media_clock_follows_video_time_not_wall_time():
    ctx = StreamContext("vid")
    t0 = ctx.clock(0.0)
    t1 = ctx.clock(2.5)  # analysed instantly, but 2.5 s of video elapsed
    assert abs((t1 - t0) - 2.5) < 1e-6
    assert ctx.restarted is False


def test_backward_seek_restarts_stream():
    ctx = StreamContext("vid")
    ctx.clock(0.0)
    ctx.tracker.update([_det(100, 100)])
    ctx.tracker.update([_det(102, 100)])
    assert ctx.tracker.tracks
    ctx.clock(5.0 - 4.9)  # small step forward: fine
    ctx.clock(0.0)        # back in time: seek
    assert ctx.restarted is True
    assert not ctx.tracker.tracks


def test_large_forward_jump_restarts_but_normal_playback_does_not():
    ctx = StreamContext("vid")
    ctx.clock(1.0)
    ctx.clock(1.0 + MAX_FORWARD_GAP_S - 0.5)
    assert ctx.restarted is False
    ctx.clock(1.0 + 3 * MAX_FORWARD_GAP_S)
    assert ctx.restarted is True


def test_streams_are_isolated_and_reset_individually():
    reg = StreamRegistry()
    a, b = reg.get("live-camera"), reg.get("video-upload")
    assert a is not b and reg.get("live-camera") is a
    for _ in range(3):
        a.tracker.update([_det(100, 100)])
        b.tracker.update([_det(300, 100)])
    reg.reset("video-upload")
    assert a.tracker.tracks and not b.tracker.tracks
    reg.reset()
    assert not a.tracker.tracks


def test_worker_ids_are_per_tracker():
    t1, t2 = ByteTracker(), ByteTracker()
    w1 = [t1.update([_det(100, 100)]) for _ in range(3)][-1]
    w2 = [t2.update([_det(400, 100)]) for _ in range(3)][-1]
    assert w1[0]["worker_id"] == w2[0]["worker_id"]  # both start at the first ID
    t1.reset()
    assert t1.get_stats()["total_ids_assigned"] == 0
    assert t2.get_stats()["total_ids_assigned"] >= 1


def test_cooldown_is_scoped_per_stream():
    mgr = AlertCooldownManager()
    ev = {"worker_id": "W-001", "type": "FALL", "zone": "Z", "timestamp": time.time(), "evidence": []}
    new_a, _ = mgr.process_event({**ev, "stream_id": "live-camera"})
    new_b, _ = mgr.process_event({**ev, "stream_id": "video-upload"})
    again_a, _ = mgr.process_event({**ev, "stream_id": "live-camera"})
    assert new_a and new_b and not again_a
    mgr.reset_stream("live-camera")
    new_a2, _ = mgr.process_event({**ev, "stream_id": "live-camera"})
    assert new_a2
