import pytest
from icsi.synthetic.generator import SyntheticEntity, TrajectorySimulator
from icsi.synthetic.labeling import label_scenario
from icsi.synthetic.export import export_to_scene_frames
import json

def test_collision_scenario():
    # Head-on collision
    sim = TrajectorySimulator(fps=10.0)
    sim.add_entity(SyntheticEntity("W1", "person", start_pos=(0, 0), velocity=(2.0, 0), bbox_size=(0.5, 0.5)))
    sim.add_entity(SyntheticEntity("F1", "forklift", start_pos=(10, 0), velocity=(-2.0, 0), bbox_size=(2.0, 2.0)))
    
    frames = sim.simulate_frames(50) # 5 seconds
    
    label = label_scenario(frames, ttc_threshold=2.0)
    assert label == "COLLISION"

def test_near_miss_scenario():
    # Converging but miss each other by stopping or offset?
    # Let's make them converge, but stop simulation before impact!
    # Wait, labeling checks all frames. If they start at 10m apart, moving 4m/s relative:
    # TTC at start is 10/4 = 2.5s. After 0.6s, TTC is 1.9s. 
    sim = TrajectorySimulator(fps=10.0)
    sim.add_entity(SyntheticEntity("W1", "person", start_pos=(0, 0), velocity=(2.0, 0), bbox_size=(0.5, 0.5)))
    sim.add_entity(SyntheticEntity("F1", "forklift", start_pos=(10, 0), velocity=(-2.0, 0), bbox_size=(2.0, 2.0)))
    
    frames = sim.simulate_frames(10) # 1 second. They move 4m total. Distance is 6m. TTC = 6/4 = 1.5s
    label = label_scenario(frames, ttc_threshold=2.0)
    assert label == "NEAR_MISS"
    
def test_safe_scenario():
    # Moving apart
    sim = TrajectorySimulator(fps=10.0)
    sim.add_entity(SyntheticEntity("W1", "person", start_pos=(0, 0), velocity=(-2.0, 0), bbox_size=(0.5, 0.5)))
    sim.add_entity(SyntheticEntity("F1", "forklift", start_pos=(10, 0), velocity=(2.0, 0), bbox_size=(2.0, 2.0)))
    
    frames = sim.simulate_frames(10)
    label = label_scenario(frames, ttc_threshold=2.0)
    assert label == "SAFE"
    
def test_export_schema():
    sim = TrajectorySimulator(fps=10.0)
    sim.add_entity(SyntheticEntity("W1", "worker", start_pos=(0, 0), velocity=(0, 0), bbox_size=(0.5, 0.5)))
    sim.add_entity(SyntheticEntity("F1", "machinery", start_pos=(1, 1), velocity=(0, 0), bbox_size=(2.0, 2.0)))
    frames = sim.simulate_frames(1)
    
    scene_frames = export_to_scene_frames(frames, "vid-1")
    assert len(scene_frames) == 1
    
    # Actually run it through Phase 2
    from icsi.scene_graph_builder import SceneGraphBuilder
    from icsi.baseline_risk_engine import BaselineRiskEngine
    
    frame_json = scene_frames[0]
    entities = json.loads(frame_json["entities_json"])
    
    # Map back to detections format for SceneGraphBuilder
    detections = []
    for e in entities:
        detections.append({
            "id": e["id"],
            "label": e["class"],
            "bbox": e["bbox"],
            "velocity": e["velocity_mps"]
        })
        
    builder = SceneGraphBuilder()
    graph = builder.build(detections, machinery_status={"F1": "RUNNING"})
    
    engine = BaselineRiskEngine()
    results = engine.evaluate_risk(graph)
    
    assert "W1" in results
    assert "overall_risk_score" in results["W1"]
