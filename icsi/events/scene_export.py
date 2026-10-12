"""
icsi/events/scene_export.py — Convert the existing pipeline output to the
Phase 1 scene-frame schema.

This module is a pure adapter layer: it reads the tracker output already
produced by ByteTracker.update() and the YOLO workers list, and converts
them into the canonical scene-graph format stored in scene_frames.

Positions are expressed in pixels and labelled "uncalibrated".
Rule 11: use metres when a homography matrix is available; until then every
position_m and velocity_mps field is None with calibration = "uncalibrated".
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from icsi.events.query import build_relations

logger = logging.getLogger("icsi.events.scene_export")

# Calibration sentinel — replace with actual homography when available
_CALIBRATION_STATUS = "uncalibrated"


def _entity_from_tracked_worker(worker: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a single ByteTracker.to_dict() result into an entity dict.

    Input keys used (all optional with sensible defaults):
        worker_id, bbox, bbox_xywh, confidence, velocity,
        ppe_status, missing_ppe, compliant, risk_level, state
    """
    bbox = worker.get("bbox", [0, 0, 0, 0])
    bbox_xywh = worker.get("bbox_xywh", [0, 0, 0, 0])
    cx = bbox_xywh[0] if len(bbox_xywh) >= 1 else (bbox[0] + bbox[2]) / 2
    cy = bbox_xywh[1] if len(bbox_xywh) >= 2 else (bbox[1] + bbox[3]) / 2

    vel = worker.get("velocity", [0.0, 0.0])

    return {
        "id": worker.get("worker_id", f"worker_{worker.get('track_id', '?')}"),
        "track_id": worker.get("track_id"),
        "class": "person",
        "state": worker.get("state", "confirmed"),
        # Pixel-space geometry (always present)
        "bbox": bbox,                                    # [x1, y1, x2, y2] px
        "centroid_px": [round(cx, 1), round(cy, 1)],   # pixels
        "velocity_px_frame": [round(float(v), 3) for v in vel],
        # Metric-space geometry (None until camera is calibrated)
        "position_m": None,
        "velocity_mps": None,
        "calibration": _CALIBRATION_STATUS,
        # PPE compliance metadata
        "confidence": worker.get("confidence", 0.0),
        "compliant": worker.get("compliant", True),
        "missing_ppe": worker.get("missing_ppe", []),
        "risk_level": worker.get("risk_level", "LOW"),
        "compliance_score": worker.get("compliance_score"),
        "ppe_status": worker.get("ppe_status", {}),
    }


def build_scene_frame(
    tracked_workers: List[Dict[str, Any]],
    timestamp_s: float,
    video_id: Optional[str] = None,
    frame_idx: Optional[int] = None,
    proximity_threshold_px: float = 200.0,
    all_detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build a complete scene-frame dict ready for EventStore.ingest_frame().

    Parameters
    ----------
    tracked_workers   : list from ByteTracker.update() — each item is a worker dict.
    timestamp_s       : frame timestamp in seconds (wall-clock epoch for live sessions).
    video_id          : DB ID of the parent Video row (None for live sessions).
    frame_idx         : frame index within the video (None for live).
    proximity_threshold_px : max pixel distance to include in relations.
    all_detections    : raw YOLO detections (optional; stored in extra_json if provided).

    Returns
    -------
    A dict suitable for passing directly to EventStore.ingest_frame().
    """
    entities = [_entity_from_tracked_worker(w) for w in tracked_workers]
    relations = build_relations(entities, proximity_threshold_px=proximity_threshold_px)

    scene_frame: Dict[str, Any] = {
        "video_id": video_id,
        "timestamp_s": timestamp_s,
        "entities_json": json.dumps(entities),
        "relations_json": json.dumps(relations),
        "frame_idx": frame_idx,
    }
    return scene_frame


def detect_violations_from_workers(
    tracked_workers: List[Dict[str, Any]],
    timestamp_s: float,
    video_id: Optional[str] = None,
    zone: str = "Live Camera",
) -> List[Dict[str, Any]]:
    """
    Scan a list of tracked workers and return a list of event dicts
    for any workers with missing PPE (ready for EventStore.create_event()).

    Each returned dict contains all required fields for create_event().
    """
    events: List[Dict[str, Any]] = []
    for w in tracked_workers:
        missing = w.get("missing_ppe", [])
        if not missing:
            continue
        events.append({
            "event_type": "PPE_VIOLATION",
            "start_t": timestamp_s,
            "end_t": timestamp_s,
            "track_ids": [w.get("worker_id", "")],
            "zone": zone,
            "severity": w.get("risk_level", "MEDIUM"),
            "confidence": w.get("confidence"),
            "source": "yolo",
            "video_id": video_id,
            # Store which items were missing as a detail in source field
        })
    return events
