"""
icsi/condition/state_machine.py — State machine for worker condition.
"""
import json
import logging
import os
from typing import Dict, List, Any
import cv2
import numpy as np

from icsi.condition.features import (
    get_torso_angle,
    get_head_drop_speed,
    get_aspect_ratio_inversion,
    get_motion_displacement
)

logger = logging.getLogger("icsi.condition.state_machine")

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

class ConditionStateMachine:
    def __init__(self, fps: float = 25.0):
        self.fps = fps
        self.tracks = {} # track_id -> dict with history, state, state_since
        self.alerts = [] # list of generated events
        
        with open(_CONFIG_PATH, "r") as f:
            self.config = json.load(f)
            
        # Parse rest zones as shapely polygons if needed, or cv2.pointPolygonTest
        self.rest_zones = []
        for rz in self.config["zones"]["rest_zones"]:
            pts = np.array(rz["polygon"], np.int32)
            self.rest_zones.append(pts.reshape((-1, 1, 2)))

    def _in_rest_zone(self, bbox: List[float]) -> bool:
        if not self.rest_zones:
            return False
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        
        for rz in self.rest_zones:
            dist = cv2.pointPolygonTest(rz, (cx, cy), False)
            if dist >= 0:
                return True
        return False

    def update(self, tracked_workers: List[Dict[str, Any]], timestamp_s: float):
        self.alerts.clear()
        
        current_ids = set()
        
        fall_cfg = self.config["fall_detection"]
        inact_cfg = self.config["inactivity"]
        unresp_cfg = self.config["unresponsive"]
        
        history_len_s = max(inact_cfg["duration_threshold_s"], unresp_cfg["duration_after_fall_s"]) + 1.0
        history_frames = int(history_len_s * self.fps)
        
        for w in tracked_workers:
            tid = w["worker_id"]
            current_ids.add(tid)
            
            if tid not in self.tracks:
                self.tracks[tid] = {
                    "state": "UPRIGHT",
                    "state_since": timestamp_s,
                    "history": [],
                    "has_fallen": False,
                    "fall_time": None
                }
                
            trk = self.tracks[tid]
            
            # Store copy of w in history
            state_dict = {
                "timestamp_s": timestamp_s,
                "bbox": w["bbox"]
            }
            if "keypoints" in w:
                state_dict["keypoints"] = w["keypoints"]
                state_dict["keypoints_conf"] = w["keypoints_conf"]
                
            trk["history"].append(state_dict)
            if len(trk["history"]) > history_frames:
                trk["history"].pop(0)
                
            # Compute fall features
            kpts = w.get("keypoints")
            conf = w.get("keypoints_conf")
            bbox = w.get("bbox")
            
            if not bbox:
                continue
                
            in_rest = self._in_rest_zone(bbox)
            
            # 1. Fall Detection
            if trk["state"] in ("UPRIGHT", "INACTIVE", "POSSIBLE_SLEEPING"):
                angle = get_torso_angle(kpts, conf, fall_cfg["min_confidence"]) if kpts else None
                drop_speed = get_head_drop_speed(trk["history"][-int(2*self.fps):], self.fps) # last 2 seconds
                
                oldest_recent = trk["history"][-int(2*self.fps)] if len(trk["history"]) >= int(2*self.fps) else trk["history"][0]
                ar_inv = get_aspect_ratio_inversion(bbox, oldest_recent["bbox"])
                
                signals = 0
                has_sudden_drop = False
                if angle is not None and angle > fall_cfg["angle_threshold_deg"]:
                    signals += 1
                if drop_speed > fall_cfg["head_drop_speed_threshold_bhs"]:
                    signals += 1
                    has_sudden_drop = True
                if ar_inv > fall_cfg["aspect_ratio_inversion_threshold"]:
                    signals += 1
                    
                is_fall = False
                if in_rest:
                    # In a rest zone, require suddenness (head drop) to avoid triggering on slowly lying down
                    is_fall = (signals >= 2 and has_sudden_drop)
                else:
                    is_fall = (signals >= 2)
                    
                if is_fall:
                    trk["state"] = "FALL_DETECTED"
                    trk["state_since"] = timestamp_s
                    trk["has_fallen"] = True
                    trk["fall_time"] = timestamp_s
                    self.alerts.append({
                        "worker_id": tid,
                        "type": "WORKER_FALL",
                        "severity": "HIGH",
                        "timestamp": timestamp_s,
                        "metadata": {
                            "torso_angle": angle,
                            "head_drop_speed": drop_speed,
                            "aspect_ratio_inversion": ar_inv,
                            "type": "SUDDEN_FALL"
                        }
                    })
                elif (not in_rest and ar_inv > fall_cfg["aspect_ratio_inversion_threshold"]) or (drop_speed > fall_cfg.get("slow_collapse_head_drop_bhs", 0.2)):
                    trk["state"] = "POSSIBLE_SLUMP"
                    trk["state_since"] = timestamp_s

            elif trk["state"] == "POSSIBLE_SLUMP":
                time_in_state = timestamp_s - trk["state_since"]
                
                # We need to check if they have settled on the ground.
                # Only check displacement over the last 2 seconds to allow the fall itself to have large displacement.
                recent_hist = [h for h in trk["history"] if h["timestamp_s"] >= timestamp_s - 2.0]
                if len(recent_hist) > 0:
                    recent_disp = get_motion_displacement(recent_hist)
                    if recent_disp > inact_cfg["max_displacement_px"]:
                        # They are moving again! Return to UPRIGHT state
                        trk["state"] = "UPRIGHT"
                        trk["state_since"] = timestamp_s
                    elif time_in_state >= 5.0:
                        # 5 seconds of continuous stillness after a slump
                        trk["state"] = "FALL_DETECTED"
                        trk["state_since"] = timestamp_s
                        trk["has_fallen"] = True
                        trk["fall_time"] = timestamp_s
                        self.alerts.append({
                            "worker_id": tid,
                            "type": "WORKER_FALL",
                            "severity": "HIGH",
                            "timestamp": timestamp_s,
                            "metadata": {
                                "type": "SLUMP_AND_STILL",
                                "displacement": recent_disp if 'recent_disp' in locals() else 0.0
                            }
                        })
                    
            # 2. Unresponsive
            if trk["has_fallen"] and trk["state"] != "UNRESPONSIVE":
                # Check movement since fall
                time_since_fall = timestamp_s - trk["fall_time"]
                if time_since_fall >= unresp_cfg["duration_after_fall_s"]:
                    hist_since_fall = [h for h in trk["history"] if h["timestamp_s"] >= trk["fall_time"]]
                    displacement = get_motion_displacement(hist_since_fall)
                    
                    if displacement < inact_cfg["max_displacement_px"]:
                        trk["state"] = "UNRESPONSIVE"
                        trk["state_since"] = timestamp_s
                        self.alerts.append({
                            "worker_id": tid,
                            "type": "WORKER_UNRESPONSIVE",
                            "severity": "CRITICAL",
                            "timestamp": timestamp_s
                        })
                    else:
                        # They moved, cancel fall? Or just leave in DOWN_STILL
                        trk["state"] = "DOWN_STILL"
                        
            # 3. Inactivity / Sleeping
            if trk["state"] == "UPRIGHT":
                time_in_state = timestamp_s - trk["state_since"]
                if time_in_state >= inact_cfg["duration_threshold_s"]:
                    hist_recent = [h for h in trk["history"] if timestamp_s - h["timestamp_s"] <= inact_cfg["duration_threshold_s"]]
                    displacement = get_motion_displacement(hist_recent)
                    
                    if displacement < inact_cfg["max_displacement_px"]:
                        if in_rest and self.config["privacy"]["sleep_monitoring_enabled"]:
                            trk["state"] = "POSSIBLE_SLEEPING"
                            trk["state_since"] = timestamp_s
                            self.alerts.append({
                                "worker_id": tid,
                                "type": "POSSIBLE_SLEEPING",
                                "severity": "MEDIUM",
                                "timestamp": timestamp_s
                            })
                        else:
                            trk["state"] = "INACTIVE"
                            trk["state_since"] = timestamp_s
                            self.alerts.append({
                                "worker_id": tid,
                                "type": "PROLONGED_INACTIVITY",
                                "severity": "LOW",
                                "timestamp": timestamp_s
                            })

        # Cleanup lost tracks
        lost_ids = set(self.tracks.keys()) - current_ids
        for tid in list(lost_ids):
            # If track is gone for > 10 seconds, drop it
            if timestamp_s - self.tracks[tid]["history"][-1]["timestamp_s"] > 10.0:
                del self.tracks[tid]
                
    def get_alerts(self):
        return self.alerts

    def get_state(self, track_id: str):
        """Current condition state of a track (UPRIGHT, FALL_DETECTED, ...) or None if untracked."""
        trk = self.tracks.get(track_id)
        return trk["state"] if trk else None
