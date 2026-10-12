import json
import uuid
from typing import List, Dict, Any

def export_to_scene_frames(frames: List[Dict[str, Any]], video_id: str = "synthetic-video") -> List[Dict[str, Any]]:
    """
    Takes synthetic frames and formats them exactly like Phase 2 SceneFrame ORM instances.
    """
    scene_frames = []
    
    for idx, frame in enumerate(frames):
        entities = []
        relations = []
        
        for ent in frame["entities"]:
            entities.append({
                "id": ent["id"],
                "class": ent["class"],
                "bbox": ent["bbox"],
                "position_m": ent["position_m"],
                "velocity_mps": ent["velocity_mps"]
            })
            
        # Basic pairwise distance relations
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                e1 = entities[i]
                e2 = entities[j]
                
                # compute L2 distance
                dx = e1["position_m"][0] - e2["position_m"][0]
                dy = e1["position_m"][1] - e2["position_m"][1]
                dist = (dx**2 + dy**2)**0.5
                
                relations.append({
                    "entity_a": e1["id"],
                    "entity_b": e2["id"],
                    "distance_m": float(dist)
                })
                
        scene_frame = {
            "id": str(uuid.uuid4()),
            "video_id": video_id,
            "timestamp_s": frame["timestamp_s"],
            "frame_idx": idx,
            "entities_json": json.dumps(entities),
            "relations_json": json.dumps(relations),
            "created_at": 0.0
        }
        scene_frames.append(scene_frame)
        
    return scene_frames
