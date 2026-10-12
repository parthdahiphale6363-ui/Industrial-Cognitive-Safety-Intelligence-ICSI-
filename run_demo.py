import json
from icsi.scene_graph_builder import SceneGraphBuilder
from icsi.baseline_risk_engine import BaselineRiskEngine
from icsi.multimodal_rag_compliance import MultimodalRAGCompliance

def run_pipeline_demo():
    print("======================================================================")
    print("Starting Industrial Cognitive Safety Intelligence (ICSI) Baseline Demo")
    print("======================================================================\n")

    # 1. Mock Frame Data
    # Scenario:
    # - Worker 1 ('w1') is wearing safety vest but missing a hard hat and glasses.
    # - Worker 1 is located close to Machine 1 ('m1'), which is RUNNING.
    # - Bounding boxes and velocity vectors indicate they are heading toward each other.
    mock_detections = [
        {
            "id": "w1",
            "label": "worker",
            "bbox": (100.0, 100.0, 150.0, 200.0),  # Centroid at (125.0, 150.0)
            "velocity": (15.0, 5.0)                # Moving right/down
        },
        {
            "id": "v1",
            "label": "safety_vest",
            "bbox": (105.0, 120.0, 145.0, 190.0)   # Overlaps significantly with Worker 1
        },
        {
            "id": "m1",
            "label": "machinery",
            "bbox": (220.0, 140.0, 320.0, 240.0),  # Centroid at (270.0, 190.0)
            "velocity": (-10.0, -2.0)              # Moving left/up (towards Worker 1)
        }
    ]

    mock_machinery_status = {
        "m1": "RUNNING"
    }

    # 2. Initialize Core Modules
    builder = SceneGraphBuilder(proximity_threshold_px=200.0)
    risk_engine = BaselineRiskEngine(d_critical=250.0)
    rag_engine = MultimodalRAGCompliance()

    # 3. Step 1: Build Scene Graph
    print("\n--- Step 1: Building Spatio-Temporal Scene Graph ---")
    scene_graph = builder.build(mock_detections, mock_machinery_status)
    serialized_graph = builder.serialize_graph(scene_graph)
    print("Nodes and relationships extracted:")
    print(json.dumps(serialized_graph, indent=2))

    # 4. Step 2: Risk Scoring
    print("\n--- Step 2: Evaluating Spatial & Temporal Risk Profile ---")
    risk_profiles = risk_engine.evaluate_risk(scene_graph)
    print(json.dumps(risk_profiles, indent=2))

    # 5. Step 3: RAG-based Compliance Check
    print("\n--- Step 3: Performing RAG Safety Compliance Retrieval & Mitigation Plans ---")
    for worker_id, profile in risk_profiles.items():
        plan = rag_engine.generate_mitigation_plan(worker_id, profile)
        print(f"\n[Worker: {worker_id} Compliance Summary]")
        print(json.dumps(plan, indent=2))

    print("\n======================================================================")
    print("ICSI Demo completed successfully!")
    print("======================================================================")

if __name__ == "__main__":
    run_pipeline_demo()
