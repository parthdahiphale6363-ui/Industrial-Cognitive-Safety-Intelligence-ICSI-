"""
icsi/condition/features.py — Feature extraction for condition state machine.
"""
import math
import numpy as np
from typing import Dict, List, Any, Optional

def get_torso_angle(keypoints: List[List[float]], conf: List[float], min_conf: float = 0.5) -> Optional[float]:
    """
    Computes the angle (in degrees) of the torso relative to the vertical axis (y-axis).
    0 = straight up, 90 = horizontal.
    Shoulders: 5 (L), 6 (R). Hips: 11 (L), 12 (R).
    """
    if not keypoints or not conf:
        return None
        
    s_idx = [5, 6]
    h_idx = [11, 12]
    
    s_pts = [keypoints[i] for i in s_idx if conf[i] >= min_conf]
    h_pts = [keypoints[i] for i in h_idx if conf[i] >= min_conf]
    
    if not s_pts or not h_pts:
        return None
        
    # Midpoints
    cx_s = sum(p[0] for p in s_pts) / len(s_pts)
    cy_s = sum(p[1] for p in s_pts) / len(s_pts)
    
    cx_h = sum(p[0] for p in h_pts) / len(h_pts)
    cy_h = sum(p[1] for p in h_pts) / len(h_pts)
    
    dx = cx_h - cx_s
    dy = cy_h - cy_s
    
    # Angle from vertical (y-axis). 
    # If dy is large (standing), dx/dy is near 0 -> atan is 0.
    angle_rad = math.atan2(abs(dx), abs(dy)) if dy != 0 else math.pi/2
    return math.degrees(angle_rad)

def get_head_drop_speed(history: List[Dict[str, Any]], fps: float) -> float:
    """
    Computes downward speed of the head in px/s.
    History is a list of track states.
    Head points: nose(0), eyes(1,2), ears(3,4).
    """
    if len(history) < 2:
        return 0.0
        
    def _head_y(kpts, cnf):
        valid = [kpts[i][1] for i in range(5) if cnf[i] > 0.5]
        return sum(valid)/len(valid) if valid else None

    # Calculate speed over a 2.0s sliding window to find peak drop speed (handles motion blur)
    window_s = 2.0
    max_speed = 0.0
    
    valid_states = []
    for state in history:
        if "keypoints" in state and "bbox" in state:
            y = _head_y(state["keypoints"], state["keypoints_conf"])
            if y is not None:
                h = max(1.0, state["bbox"][3] - state["bbox"][1])
                valid_states.append({"t": state["timestamp_s"], "y": y, "h": h})
                
    if len(valid_states) < 2:
        return 0.0
        
    for i in range(len(valid_states)):
        for j in range(i+1, len(valid_states)):
            dt = valid_states[j]["t"] - valid_states[i]["t"]
            if dt > window_s:
                break # Sliding window exceeded
            if dt > 0:
                dy = valid_states[j]["y"] - valid_states[i]["y"]
                speed = (dy / valid_states[i]["h"]) / dt
                if speed > max_speed:
                    max_speed = speed
                    
    return max_speed

def get_aspect_ratio_inversion(bbox: List[float], old_bbox: List[float]) -> float:
    """
    Returns the ratio of (new_width/new_height) to (old_width/old_height).
    If person goes from standing (w < h) to lying (w > h), this value will be > 1.
    """
    def _ar(b):
        w = max(1.0, b[2] - b[0])
        h = max(1.0, b[3] - b[1])
        return w / h
        
    if not bbox or not old_bbox:
        return 1.0
        
    return _ar(bbox) / _ar(old_bbox)

def get_motion_displacement(history: List[Dict[str, Any]]) -> float:
    """
    Computes max distance the bounding box centroid moved in the history window.
    """
    if len(history) < 2:
        return 0.0
        
    def _centroid(b):
        return ((b[0]+b[2])/2, (b[1]+b[3])/2)
        
    centroids = []
    for state in history:
        b = state.get("bbox")
        if b:
            centroids.append(_centroid(b))
            
    if len(centroids) < 2:
        return 0.0
        
    max_d = 0.0
    c0 = centroids[-1]
    for c in centroids[:-1]:
        d = math.sqrt((c[0]-c0[0])**2 + (c[1]-c0[1])**2)
        if d > max_d:
            max_d = d
            
    return max_d
