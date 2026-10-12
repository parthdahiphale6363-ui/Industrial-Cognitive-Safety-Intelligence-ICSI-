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

def test_backtest_real_fall():
    rule_json = {
        "name": "worker_fall",
        "description": "Worker falls down",
        "severity": "CRITICAL",
        "message": "Fall detected!",
        "min_seconds": 0.0,
        "logic": {
            "subject": "worker",
            "state": "fallen"
        }
    }
    rule = Rule(**rule_json)
    
    # Create mock incidents_gt.json
    gt_path = "test_gt.json"
    with open(gt_path, "w") as f:
        json.dump({
            "clip_1": {"type": "FALL"},
            "clip_2": {"type": "PPE"},
            "clip_3": {"type": "FALL"}
        }, f)
        
    backtester = Backtester()
    res = backtester.backtest_real(rule, gt_path)
    
    assert res["true_positives"] == 2
    assert res["false_positives"] == 0
    assert res["precision"] == 1.0
    
    import os
    os.remove(gt_path)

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
    
    assert res["true_positives"] > 0
    assert res["precision"] == 1.0


