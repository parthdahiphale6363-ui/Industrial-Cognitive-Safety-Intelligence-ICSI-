"""
Regression tests for fall continuity and the WORKER_DOWN rule.

- A fall turns a tall person box into a wide one; IoU drops to ~0 and the tracker used to
  start a new ID, wiping the "was upright" history so FALL could never fire.
- One frame of keypoint noise must not raise FALL.
- A worker already on the floor when first seen (no fall to observe) raises WORKER_DOWN.
"""
from icsi.temporal_engine import TemporalEngine
from icsi.tracker import ByteTracker
from icsi.yolo_detector import YOLODetector

UPRIGHT = {"torso_angle_deg": 8.0, "head_tilt_deg": 0.0, "is_horizontal": False, "has_real_pose": True}
FLAT = {"torso_angle_deg": 80.0, "head_tilt_deg": 0.0, "is_horizontal": True, "has_real_pose": True}


def _kp(x, y, conf=0.9):
    return {"x": float(x), "y": float(y), "conf": conf}


def _seated_on_floor_pose():
    # Side view: hip level with the ankle, legs stretched forward along the floor.
    return {
        "torso_angle_deg": 30.0, "head_tilt_deg": 0.0, "is_horizontal": False, "has_real_pose": True,
        "keypoints": {
            "left_shoulder": _kp(110, 200), "right_shoulder": _kp(112, 202),
            "left_hip": _kp(120, 300), "left_knee": _kp(200, 290), "left_ankle": _kp(290, 305),
        },
    }


def _chair_sitting_pose():
    # Thigh horizontal, shin vertical: ankle well below the hip.
    return {
        "torso_angle_deg": 5.0, "head_tilt_deg": 0.0, "is_horizontal": False, "has_real_pose": True,
        "keypoints": {
            "left_shoulder": _kp(110, 150), "right_shoulder": _kp(112, 152),
            "left_hip": _kp(115, 250), "left_knee": _kp(195, 250), "left_ankle": _kp(195, 335),
        },
    }


def _worker(bbox):
    return {"bbox": list(map(float, bbox)), "confidence": 0.9, "missing_ppe": [], "compliant": True}


def test_fall_keeps_the_same_track_id():
    tracker = ByteTracker()
    standing = [400, 100, 500, 400]          # tall box
    ids = set()
    for _ in range(5):
        out = tracker.update([_worker(standing)])
        ids |= {w["worker_id"] for w in out}
    for lying in ([330, 300, 600, 400], [320, 310, 610, 400]):   # wide box on the floor, IoU ~0.15
        out = tracker.update([_worker(lying)])
        ids |= {w["worker_id"] for w in out}
    assert len(ids) == 1


def test_shrinking_box_does_not_break_tracking():
    # Box width halves in one step (e.g. detection switching from full to partial body):
    # extrapolated width velocity used to drive the prediction negative.
    tracker = ByteTracker()
    seq = [[40, 80, 690, 370], [20, 105, 280, 370], [5, 118, 290, 365], [2, 124, 280, 366]]
    ids = set()
    for b in seq:
        ids |= {w["worker_id"] for w in tracker.update([_worker(b)])}
    assert len(ids) == 1


def test_far_detection_is_not_center_matched():
    tracker = ByteTracker()
    for _ in range(4):
        tracker.update([_worker([0, 0, 100, 300])])
    original = tracker.tracks[0]
    tracker.update([_worker([900, 0, 1000, 300])])
    assert original.time_since_update == 1          # not updated by the far detection
    assert len(tracker.tracks) == 2                 # the far detection started its own track


def test_fall_detected_through_tracker_and_engine():
    tracker, engine = ByteTracker(), TemporalEngine()
    t, events = 0.0, []
    boxes = [[400, 100, 500, 400]] * 6 + [[330, 300, 600, 400]] * 3
    poses = [UPRIGHT] * 6 + [FLAT] * 3
    for b, p in zip(boxes, poses):
        for w in tracker.update([_worker(b)]):
            events += engine.process_worker_frame(w["worker_id"], w["bbox"], p, timestamp=t)
        t += 0.2
    assert any(e["type"] == "FALL" for e in events)


def test_single_noisy_frame_is_not_a_fall():
    engine = TemporalEngine()
    events = []
    for i in range(10):
        events += engine.process_worker_frame("W-1", [100, 100, 160, 400], UPRIGHT, timestamp=i * 0.2)
    # One frame of torso noise with a shrunken box, then upright again.
    events += engine.process_worker_frame("W-1", [100, 250, 160, 400], FLAT, timestamp=2.0)
    events += engine.process_worker_frame("W-1", [100, 100, 160, 400], UPRIGHT, timestamp=2.2)
    assert not any(e["type"] == "FALL" for e in events)


def test_worker_already_on_floor_raises_worker_down():
    engine = TemporalEngine()
    events = []
    for i in range(16):   # 3.2 s
        events = engine.process_worker_frame("W-1", [100, 180, 300, 320], _seated_on_floor_pose(), timestamp=i * 0.2)
        if any(e["type"] == "WORKER_DOWN" for e in events):
            break
    down = [e for e in events if e["type"] == "WORKER_DOWN"]
    assert down and down[0]["severity_level"] == 2
    assert not any(e["type"] == "ABNORMAL_POSTURE" for e in events)


def test_worker_down_needs_the_full_window():
    engine = TemporalEngine()
    for i in range(10):   # 1.8 s < WORKER_DOWN_SECONDS
        events = engine.process_worker_frame("W-1", [100, 180, 300, 320], _seated_on_floor_pose(), timestamp=i * 0.2)
        assert not any(e["type"] == "WORKER_DOWN" for e in events)


def test_chair_sitting_is_not_worker_down():
    engine = TemporalEngine()
    events = []
    for i in range(30):
        events += engine.process_worker_frame("W-1", [80, 100, 220, 340], _chair_sitting_pose(), timestamp=i * 0.2)
    assert not any(e["type"] == "WORKER_DOWN" for e in events)


def test_coco_persons_only_fill_gaps():
    det = YOLODetector.__new__(YOLODetector)   # merge logic only; no model load
    ppe = [{"class": "person", "confidence": 0.8, "bbox": [0, 0, 100, 300]}]
    coco = [
        {"class": "person", "confidence": 0.9, "bbox": [5, 5, 105, 305]},      # same person
        {"class": "person", "confidence": 0.7, "bbox": [400, 200, 700, 330]},  # missed by PPE model
    ]
    merged = det._merge_persons(ppe, coco)
    assert [p["bbox"] for p in merged] == [[0, 0, 100, 300], [400, 200, 700, 330]]


def test_posture_alerts_are_opt_in():
    from icsi.incident_engine import _rule_enabled
    assert _rule_enabled({"hardhat": True}, "posture") is False
    assert _rule_enabled(None, "posture") is False
    assert _rule_enabled({"posture": True}, "posture") is True
    assert _rule_enabled({"hardhat": True}, "fall_detection") is True


def _snap(t, bbox, torso):
    from icsi.temporal_engine import WorkerFrameSnapshot
    return WorkerFrameSnapshot(t, bbox, {"torso_angle_deg": torso, "keypoints": {}, "has_real_pose": True})


def test_window_coverage_at_low_frame_rate():
    """Frames 0.32 s apart (3 fps) must still cover a 2.5 s window."""
    from icsi.temporal_engine import TemporalWorkerState
    st = TemporalWorkerState("W-001")
    for i in range(12):
        st.add_snapshot(_snap(100.0 + i * 0.32, [0, 0, 100, 200], 5.0))
    samples, covered = st._window(st.history[-1], 2.5)
    assert covered and len(samples) == 8


def test_window_not_covered_after_tracking_gap():
    from icsi.temporal_engine import TemporalWorkerState
    st = TemporalWorkerState("W-001")
    st.add_snapshot(_snap(100.0, [0, 0, 100, 200], 5.0))
    for i in range(4):
        st.add_snapshot(_snap(103.0 + i * 0.32, [0, 0, 100, 200], 5.0))  # 3 s gap before these
    _, covered = st._window(st.history[-1], 2.5)
    assert not covered


def test_person_leaving_top_of_frame_is_not_a_fall():
    """Box cut short and wide by the top edge while the person walks away: no FALL."""
    from icsi.temporal_engine import TemporalWorkerState
    st = TemporalWorkerState("W-002")
    frames = [(0.0, [300, 0, 565, 369], 2.0), (0.3, [300, 0, 640, 365], 10.0),
              (0.6, [300, 0, 640, 183], 75.0), (0.7, [300, 0, 687, 156], 77.0)]
    events = []
    for t, bbox, torso in frames:
        snap = _snap(200.0 + t, bbox, torso)
        st.add_snapshot(snap)
        events += st.analyze_behavior(snap)
    assert not any(e["type"] == "FALL" for e in events)


def test_box_shrinking_evenly_is_not_a_fall():
    """A helper kneeling behind a fallen worker: the box shrinks in width and height alike
    and the half-hidden pose reads a tilted torso. Measured on 'fallen worker.mp4' at 22.8 s."""
    from icsi.temporal_engine import TemporalWorkerState
    st = TemporalWorkerState("W-007")
    frames = [(19.35, [0, 67, 146, 255], 14.0), (20.02, [0, 73, 134, 267], 0.0),
              (20.69, [0, 115, 111, 267], 10.0), (21.35, [0, 112, 106, 291], 19.0),
              (22.29, [0, 120, 93, 262], 13.0), (22.56, [0, 128, 90, 254], 2.0),
              (22.69, [0, 129, 89, 251], 65.0), (22.82, [0, 131, 87, 250], 57.0)]
    events = []
    for t, bbox, torso in frames:
        snap = _snap(t, bbox, torso)
        st.add_snapshot(snap)
        events += st.analyze_behavior(snap)
    assert not any(e["type"] == "FALL" for e in events)


# Person boxes measured by the detector at 10 fps on the UR Fall Detection dataset
# (front camera): (seconds, [x1, y1, x2, y2], pose torso angle).
_UR_FALL_02 = [(0.9, [374, 90, 579, 456], 8), (1.0, [366, 92, 548, 454], 7), (1.1, [366, 94, 532, 454], 11),
               (1.2, [368, 95, 519, 450], 10), (1.3, [364, 102, 506, 453], 17), (1.4, [355, 107, 493, 452], 19),
               (1.5, [348, 113, 502, 454], 27), (1.6, [354, 124, 557, 460], 24), (1.7, [344, 127, 584, 457], 36),
               (1.8, [299, 140, 526, 460], 40), (1.9, [278, 155, 512, 463], 48), (2.0, [231, 182, 476, 468], 42),
               (2.1, [199, 235, 445, 483], 4), (2.2, [189, 271, 454, 485], 82), (2.3, [176, 284, 447, 488], 68),
               (2.7, [104, 318, 445, 482], 71), (2.8, [89, 330, 439, 483], 0)]
_UR_BEND_PICK_UP = [(3.2, [261, 29, 381, 422], 10), (3.4, [234, 29, 347, 423], 7), (3.6, [197, 36, 314, 430], 11),
                    (3.8, [180, 44, 295, 426], 14), (4.0, [151, 56, 268, 428], 8), (4.1, [144, 66, 259, 424], 8),
                    (4.2, [134, 79, 253, 430], 7), (4.3, [129, 84, 250, 425], 8), (4.4, [125, 93, 243, 423], 7),
                    (4.5, [129, 107, 244, 421], 12), (4.6, [134, 119, 252, 417], 17), (4.7, [138, 130, 255, 413], 28),
                    (4.8, [141, 143, 256, 411], 34), (4.9, [142, 154, 257, 408], 54), (5.0, [144, 167, 259, 406], 54),
                    (5.1, [147, 180, 261, 405], 62), (5.2, [142, 189, 260, 404], 76), (5.3, [143, 197, 262, 402], 18),
                    (5.4, [146, 202, 263, 400], 18), (5.5, [147, 205, 264, 398], 63), (5.6, [148, 204, 267, 396], 2),
                    (5.7, [156, 204, 269, 395], 15), (5.8, [156, 199, 268, 394], 64), (5.9, [151, 188, 263, 392], 52),
                    (6.0, [142, 176, 262, 389], 56), (6.2, [124, 152, 263, 389], 43), (6.4, [122, 113, 263, 388], 27),
                    (6.6, [144, 79, 268, 390], 12), (6.8, [160, 56, 277, 395], 1)]


def _run_series(series, step=1):
    from icsi.temporal_engine import TemporalWorkerState
    st = TemporalWorkerState("W-001")
    events = []
    for t, bbox, torso in series[::step]:
        snap = _snap(t, bbox, torso)
        st.add_snapshot(snap)
        events += st.analyze_behavior(snap)
    return [e for e in events if e["type"] == "FALL"]


def test_real_fall_detected_from_box_motion_although_pose_is_noisy():
    """Torso angle jumps between 4 and 82 deg while the person lies down; the box tells the fall."""
    falls = _run_series(_UR_FALL_02)
    assert len(falls) == 1
    assert falls[0]["timestamp"] <= 2.3


def test_real_fall_detected_at_half_frame_rate():
    assert len(_run_series(_UR_FALL_02, step=2)) == 1


def test_bending_to_pick_something_up_is_not_a_fall():
    """Box top drops 45% of body height, but over 1.1 s and the box never turns flat."""
    assert _run_series(_UR_BEND_PICK_UP) == []


# Live webcam (640x360, ~10 fps): mid-fall the detector briefly returns two boxes for the person
# and the tracker hands the falling body a new ID (W-001 -> W-014) before it lies flat.
_LIVE_ID_SWITCH_FALL = [
    (1.4, "W-001", [230, 4, 372, 184]), (1.49, "W-001", [215, 6, 357, 194]), (1.6, "W-001", [198, 0, 336, 180]),
    (1.69, "W-001", [173, 0, 320, 176]), (1.79, "W-001", [148, 0, 300, 172]), (1.9, "W-001", [122, 0, 289, 172]),
    (1.99, "W-001", [105, 13, 278, 211]), (2.08, "W-001", [87, 14, 275, 232]), (2.17, "W-001", [84, 13, 275, 251]),
    (2.26, "W-001", [61, 16, 258, 259]), (2.37, "W-001", [49, 19, 230, 216]), (2.46, "W-001", [27, 46, 201, 221]),
    (2.57, "W-001", [12, 49, 186, 222]), (2.57, "W-014", [2, 162, 243, 341]), (2.72, "W-014", [-1, 130, 220, 338]),
    (2.85, "W-014", [0, 138, 227, 349]), (2.94, "W-014", [0, 154, 216, 340]), (3.13, "W-014", [1, 230, 177, 357]),
    (3.21, "W-014", [3, 248, 176, 351]), (3.31, "W-014", [0, 256, 158, 346]), (3.54, "W-014", [3, 258, 161, 336]),
    (3.72, "W-014", [1, 249, 152, 332]), (3.82, "W-014", [7, 242, 167, 334]), (3.93, "W-014", [2, 237, 154, 328]),
]


def _run_engine(series, shift_new_id_x=0):
    engine = TemporalEngine()
    falls = []
    for t, wid, (x1, y1, x2, y2) in series:
        dx = shift_new_id_x if wid != "W-001" else 0
        events = engine.process_worker_frame(wid, [x1 + dx, y1, x2 + dx, y2], {"frame_h": 360, "frame_w": 640}, 100.0 + t)
        falls += [(wid, e) for e in events if e["type"] == "FALL"]
    return falls


def test_fall_detected_when_tracker_switches_id_mid_fall():
    falls = _run_engine(_LIVE_ID_SWITCH_FALL)
    assert [wid for wid, _ in falls] == ["W-014"]


def test_new_id_beside_a_person_does_not_inherit_their_history():
    """Same boxes, but the new ID appears 400 px to the side: a different person, so no fall."""
    assert _run_engine(_LIVE_ID_SWITCH_FALL, shift_new_id_x=400) == []
