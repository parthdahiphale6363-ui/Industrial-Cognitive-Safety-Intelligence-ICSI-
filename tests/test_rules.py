import pytest
from pydantic import ValidationError
from icsi.rules.dsl import Rule
from icsi.rules.engine import RuleEngine
from icsi.rules.backtest import Backtester
import json

def test_schema_rejection():
    # Missing required field "message", "description"
    bad_json = {
        "name": "bad_rule",
        "severity": "HIGH",
        "logic": {
            "subject": "worker",
            "state": "fallen"
        }
    }
    
    with pytest.raises(ValidationError) as exc:
        Rule(**bad_json)
        
    assert "description" in str(exc.value)
    assert "message" in str(exc.value)

def test_engine_correctness_proximity():
    # 2 seconds inside distance
    frames = [
        {"timestamp_s": 0.0, "entities_json": json.dumps([{"id": "w1", "class": "worker", "bbox": [0,0,10,10]}, {"id": "m1", "class": "machinery", "bbox": [1000,1000,1010,1010]}])},
        {"timestamp_s": 1.0, "entities_json": json.dumps([{"id": "w1", "class": "worker", "bbox": [0,0,10,10]}, {"id": "m1", "class": "machinery", "bbox": [15,15,25,25]}])}, # Close!
        {"timestamp_s": 2.0, "entities_json": json.dumps([{"id": "w1", "class": "worker", "bbox": [0,0,10,10]}, {"id": "m1", "class": "machinery", "bbox": [15,15,25,25]}])}, # Close!
        {"timestamp_s": 3.0, "entities_json": json.dumps([{"id": "w1", "class": "worker", "bbox": [0,0,10,10]}, {"id": "m1", "class": "machinery", "bbox": [15,15,25,25]}])}, # Close!
        {"timestamp_s": 4.0, "entities_json": json.dumps([{"id": "w1", "class": "worker", "bbox": [0,0,10,10]}, {"id": "m1", "class": "machinery", "bbox": [1000,1000,1010,1010]}])},
    ]
    
    # 2.0 second min duration rule
    rule_json = {
        "name": "prox_rule",
        "description": "Worker near machine",
        "severity": "HIGH",
        "message": "Too close!",
        "min_seconds": 2.0,
        "logic": {
            "subject": "worker",
            "relation": {"type": "within_distance", "target": "machinery", "value": 150.0} # pixels
        }
    }
    rule = Rule(**rule_json)
    
    engine = RuleEngine()
    hits = engine.evaluate_timeline(rule, frames)
    
    assert len(hits) == 1
    assert hits[0]["timestamp_s"] == 3.0 # Starts at 1.0, hits at 3.0 (2 seconds duration)

def _fall_rule():
    return Rule(**{
        "name": "worker_fall",
        "description": "Worker falls down",
        "severity": "CRITICAL",
        "message": "Fall detected!",
        "min_seconds": 0.0,
        "logic": {"subject": "worker", "state": "fallen"},
    })


def _temp_store(tmp_path):
    from icsi.events.store import EventStore
    return EventStore(db_url="sqlite:///" + str(tmp_path / "events.db").replace("\\", "/"))


def _store_clip(store, filename, poses):
    """Register an analysed clip with one worker whose pose follows `poses` (one per second)."""
    from icsi.events.scene_export import build_scene_frame
    vid = store.create_video({"filename": filename, "fps": 5.0})["id"]
    states = {"standing": "UPRIGHT", "fallen": "FALL_DETECTED"}
    for t, pose in enumerate(poses):
        worker = {"worker_id": "W-001", "bbox": [0, 0, 50, 100], "condition_state": states[pose]}
        store.ingest_frame(build_scene_frame([worker], float(t), vid, t))
    return vid


def test_backtest_real_scores_stored_frames(tmp_path):
    store = _temp_store(tmp_path)
    _store_clip(store, "fall_a.mp4", ["standing", "fallen", "fallen"])
    _store_clip(store, "1234abcd_fall_b.mp4", ["standing", "standing"])   # upload of fall_b.mp4, missed
    _store_clip(store, "ppe.mp4", ["standing", "standing"])
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"incidents": [
        {"video_file": "fall_a.mp4", "type": "WORKER_FALL"},
        {"video_file": "fall_b.mp4", "type": "WORKER_FALL"},
        {"video_file": "ppe.mp4", "type": "PPE_VIOLATION"},
        {"video_file": "never_run.mp4", "type": "WORKER_FALL"},
    ]}))

    res = Backtester(event_store=store).backtest_real(_fall_rule(), str(gt))

    assert res["true_positives"] == 1
    assert res["false_negatives"] == 1
    assert res["false_positives"] == 0
    assert res["precision"] == 1.0
    assert res["recall"] == 0.5
    assert res["clips_not_analysed"] == ["never_run.mp4"]
    outcomes = {c["clip"]: c["outcome"] for c in res["per_clip"]}
    assert outcomes == {"fall_a.mp4": "TP", "fall_b.mp4": "FN", "ppe.mp4": "TN"}


def test_backtest_real_without_analysed_clips_is_an_error(tmp_path):
    store = _temp_store(tmp_path)
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"incidents": [{"video_file": "x.mp4", "type": "WORKER_FALL"}]}))
    res = Backtester(event_store=store).backtest_real(_fall_rule(), str(gt))
    assert "error" in res and "x.mp4" in res["error"]


def test_state_rule_checks_every_worker():
    engine = RuleEngine()
    frame = {"timestamp_s": 0.0, "entities_json": json.dumps([
        {"id": "W-001", "class": "person", "pose": "standing"},
        {"id": "W-002", "class": "person", "pose": "fallen"},
    ])}
    assert len(engine.evaluate_timeline(_fall_rule(), [frame])) == 1


def test_backtest_synthetic_proximity():
    from icsi.synthetic.generator import TrajectorySimulator, SyntheticEntity
    from icsi.synthetic.export import export_to_scene_frames
    
    # Generate 100 frames where worker and machinery cross paths
    sim = TrajectorySimulator(fps=10.0)
    sim.add_entity(SyntheticEntity("W1", "worker", start_pos=(0, 0), velocity=(1.0, 1.0), bbox_size=(0.5, 0.5)))
    sim.add_entity(SyntheticEntity("M1", "machinery", start_pos=(10, 10), velocity=(-1.0, -1.0), bbox_size=(2.0, 2.0)))
    frames = sim.simulate_frames(100)
    scene_frames = export_to_scene_frames(frames, "vid_synth")
    
    # 2.0 second min duration rule
    rule_json = {
        "name": "prox_rule",
        "description": "Worker near machine",
        "severity": "HIGH",
        "message": "Too close!",
        "min_seconds": 0.5,
        "logic": {
            "subject": "worker",
            "relation": {"type": "within_distance", "target": "machinery", "value": 100.0} # px equivalent distance for mock
        }
    }
    rule = Rule(**rule_json)
    backtester = Backtester()
    res = backtester.backtest_synthetic(rule, scene_frames)
    
    assert res["hits"] > 0
    assert res["frames_evaluated"] == len(scene_frames)


