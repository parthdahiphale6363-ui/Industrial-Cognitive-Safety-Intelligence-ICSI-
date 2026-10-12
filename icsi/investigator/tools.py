import os
from typing import Dict, Any, List, Optional
import json

from icsi.events.store import get_event_store

def query_events(query: str, time_range: Optional[tuple] = None, event_type: Optional[str] = None) -> Dict[str, Any]:
    store = get_event_store()
    # If a specific event_id or video_id is requested
    if query.startswith("EV-") or len(query) > 20: # simple heuristic for UUID
        # Check if it's an event ID
        event = store.get_event(query)
        if event:
            return {
                "events": [event],
                "truncated": False,
                "total_matches": 1,
                "message": "Found specific event."
            }
        
        # If not an event, maybe it's a video_id. Query events for this video.
        video_events = store.query_events(video_id=query, event_type=event_type, limit=20)
        if video_events:
            return {
                "events": video_events[:5],
                "truncated": len(video_events) > 5,
                "total_matches": len(video_events),
                "message": f"Found {len(video_events)} events for video_id. Showing top 5."
            }
            
    events = store.query_events(event_type=event_type, limit=20)
    
    # Simple keyword search on description if any
    filtered = []
    for e in events:
        desc = e.get("description", "")
        if desc is None:
            desc = ""
        if query.lower() in desc.lower() or query.lower() in e.get("event_type", "").lower() or query in e.get("id", "") or query == e.get("video_id", ""):
            filtered.append(e)
            
    if not filtered:
        return {
            "events": [],
            "truncated": False,
            "total_matches": 0,
            "message": "No matching events found."
        }
        
    return {
        "events": filtered[:5],
        "truncated": len(filtered) > 5,
        "total_matches": len(filtered),
        "message": f"Showing top {min(len(filtered), 5)} matches."
    }

def get_scene_at(timestamp: float, video_id: str) -> Dict[str, Any]:
    store = get_event_store()
    scene = store.get_scene_at(video_id, timestamp)
    if not scene:
        return {
            "entities": [],
            "truncated": False,
            "total_entities": 0,
            "message": "No scene data found for this timestamp."
        }
        
    entities = scene.get("entities", [])
    return {
        "entities": entities,
        "truncated": False,
        "total_entities": len(entities),
        "message": f"Showing {len(entities)} entities."
    }

def compute_ttc(object_a_id: str, object_b_id: str, time_window: tuple) -> float:
    # Mock TTC computation
    return 1.5

def get_clip(start_time: float, end_time: float, camera_id: str) -> str:
    """Returns the local file path (str) to the generated/extracted video clip."""
    # Returns a fake path inside /data/clips for testing
    return f"/data/clips/{camera_id}_{int(start_time)}_{int(end_time)}.mp4"

def lookup_osha(query: str) -> str:
    # Would use MultimodalRAGCompliance
    return "OSHA Standard 1910.178: Forklift operation rules..."

def get_worker_history(worker_id: str) -> Dict[str, Any]:
    return {
        "worker_id": worker_id,
        "incidents": ["EV-005"]
    }
