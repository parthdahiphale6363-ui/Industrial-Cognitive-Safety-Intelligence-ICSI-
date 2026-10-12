"""
icsi/investigation/stitching.py — Track stitching second pass.
Bridges broken IDs without mutating the immutable event store.
Returns a mapping of {original_track_id: stitched_track_id}.
"""
import json
import logging
import math
from typing import Any, Dict, List, Tuple

from icsi.events.store import get_event_store
from icsi.events.models import SceneFrame, Track
from sqlalchemy import select

logger = logging.getLogger("icsi.investigation.stitching")

def compute_track_stitching(video_id: str, gap_threshold_s: float = 3.0, distance_threshold_px: float = 100.0) -> Dict[str, str]:
    """
    Analyzes track lifetimes and scene frames to find broken tracks.
    Returns a mapping of {old_id: master_id}.
    """
    store = get_event_store()
    
    # Get all tracks for this video
    with store._session() as s:
        tracks = s.execute(select(Track).where(Track.video_id == video_id).order_by(Track.first_seen_t)).scalars().all()
        track_list = [{"id": t.id, "video_id": t.video_id, "track_label": t.track_label, "first_seen_t": t.first_seen_t, "last_seen_t": t.last_seen_t} for t in tracks]
        
    if not track_list:
        return {}
        
    # Get last known position of each track by querying the scene frames near its last_seen_t
    # To keep it efficient, we extract all entities from all scene_frames for this video.
    with store._session() as s:
        frames = s.execute(select(SceneFrame).where(SceneFrame.video_id == video_id).order_by(SceneFrame.timestamp_s)).scalars().all()
        
    # track_id -> list of (timestamp, centroid)
    history: Dict[str, List[Tuple[float, Tuple[float, float]]]] = {}
    
    for f in frames:
        t = f.timestamp_s
        entities = json.loads(f.entities_json)
        for e in entities:
            tid = e.get("id")
            if not tid:
                continue
            if "centroid_px" in e:
                history.setdefault(tid, []).append((t, (e["centroid_px"][0], e["centroid_px"][1])))
            elif "bbox" in e and len(e["bbox"]) == 4:
                bbox = e["bbox"]
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                history.setdefault(tid, []).append((t, (cx, cy)))

    # Identify potential merges
    # Sort tracks by first_seen
    mapping = {}
    master_tracks = [] # list of dicts: id, end_t, end_pos
    
    # We iterate over tracks sorted by first appearance
    for t in sorted(track_list, key=lambda x: x["first_seen_t"]):
        tid = t["track_label"]
        start_t = t["first_seen_t"]
        end_t = t["last_seen_t"]
        
        hist = history.get(tid, [])
        if not hist:
            continue
            
        start_pos = hist[0][1]
        end_pos = hist[-1][1]
        
        # Check if this track is a continuation of an ended master track
        best_match = None
        best_dist = float('inf')
        
        for m in master_tracks:
            time_gap = start_t - m["end_t"]
            if 0 < time_gap <= gap_threshold_s:
                # Check spatial distance
                dist = math.sqrt((start_pos[0] - m["end_pos"][0])**2 + (start_pos[1] - m["end_pos"][1])**2)
                if dist < distance_threshold_px and dist < best_dist:
                    best_match = m
                    best_dist = dist
                    
        if best_match:
            mapping[tid] = best_match["id"]
            best_match["end_t"] = end_t
            best_match["end_pos"] = end_pos
        else:
            mapping[tid] = tid
            master_tracks.append({
                "id": tid,
                "end_t": end_t,
                "end_pos": end_pos
            })
            
    # Flatten chains if A->B and B->C
    final_mapping = {}
    for tid, master in mapping.items():
        curr = master
        while curr in mapping and mapping[curr] != curr:
            curr = mapping[curr]
        final_mapping[tid] = curr

    stitched_count = sum(1 for k, v in final_mapping.items() if k != v)
    logger.info(f"Stitching completed: {stitched_count} tracks merged.")
    return final_mapping
