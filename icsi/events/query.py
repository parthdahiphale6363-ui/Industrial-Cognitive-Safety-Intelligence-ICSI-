"""
icsi/events/query.py — Geometric queries on stored scene data.

Functions
---------
compute_ttc  : Time-To-Collision between two moving entities.
compute_pet  : Post-Encroachment Time between two entities in a zone.
scene_at_t   : Thin wrapper around EventStore.get_scene_at().

Calibration note (Rule 11)
--------------------------
All distance and speed quantities are expressed in PIXELS (px) and
PIXELS-PER-FRAME (px/frame) unless a camera homography matrix is
configured in feature_flags.json.  Results are tagged with
``"calibration": "uncalibrated"`` until a homography is provided.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("icsi.events.query")


# ---------------------------------------------------------------------------
# TTC — Time-To-Collision
# ---------------------------------------------------------------------------

def compute_ttc(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float],
) -> Dict[str, Any]:
    """
    Compute the Time-To-Collision between entity A and entity B.

    Parameters
    ----------
    pos_a, pos_b : (x, y) centroid positions in **pixels**.
    vel_a, vel_b : (vx, vy) velocities in **pixels per frame**.

    Returns
    -------
    {
        "ttc_frames"   : float | None   — frames until collision (None = no approach),
        "ttc_seconds"  : None,          — always None (uncalibrated; need fps+metres),
        "distance_px"  : float          — current pixel distance,
        "calibration"  : "uncalibrated",
        "approaching"  : bool
    }

    Algorithm
    ---------
    Uses the dot product of relative position and relative velocity.
    TTC = dot(r, v_rel) / |v_rel|²   where r = pos_b - pos_a,
                                            v_rel = vel_a - vel_b.

    If dot(r, v_rel) ≤ 0, entities are moving apart → TTC is infinite.
    """
    rx = pos_b[0] - pos_a[0]
    ry = pos_b[1] - pos_a[1]
    distance_px = math.sqrt(rx ** 2 + ry ** 2)

    # Relative velocity of A with respect to B
    vx = vel_a[0] - vel_b[0]
    vy = vel_a[1] - vel_b[1]
    dot_rv = rx * vx + ry * vy
    v_rel_sq = vx ** 2 + vy ** 2

    if dot_rv <= 0 or v_rel_sq < 1e-9:
        return {
            "ttc_frames": None,
            "ttc_seconds": None,
            "distance_px": round(distance_px, 2),
            "calibration": "uncalibrated",
            "approaching": False,
        }

    ttc_frames = max(0.0, dot_rv / v_rel_sq)
    return {
        "ttc_frames": round(ttc_frames, 4),
        "ttc_seconds": None,   # needs calibrated fps + metres
        "distance_px": round(distance_px, 2),
        "calibration": "uncalibrated",
        "approaching": True,
    }


# ---------------------------------------------------------------------------
# PET — Post-Encroachment Time
# ---------------------------------------------------------------------------

def compute_pet(
    zone_exit_t_a: float,
    zone_entry_t_b: float,
) -> Dict[str, Any]:
    """
    Compute Post-Encroachment Time between entity A leaving a zone and
    entity B entering the same zone.

    Parameters
    ----------
    zone_exit_t_a  : float — timestamp (seconds) when entity A left the zone.
    zone_entry_t_b : float — timestamp (seconds) when entity B entered the zone.

    Returns
    -------
    {
        "pet_seconds"  : float   — PET in seconds (negative = overlap/conflict),
        "conflict"     : bool    — True when entities overlapped in the zone,
        "calibration"  : "uncalibrated"
    }

    Notes
    -----
    PET is computed in SECONDS from the stored timestamps.
    It is labelled "uncalibrated" because the timestamps come from
    frame counts; spatial accuracy depends on camera homography.
    A negative PET means the two entities were in the zone simultaneously
    (a conflict event).
    """
    pet = zone_entry_t_b - zone_exit_t_a
    return {
        "pet_seconds": round(pet, 4),
        "conflict": pet <= 0.0,
        "calibration": "uncalibrated",
    }


# ---------------------------------------------------------------------------
# Scene-graph helpers
# ---------------------------------------------------------------------------

def entities_distance_px(entity_a: Dict[str, Any], entity_b: Dict[str, Any]) -> float:
    """
    Pixel distance between the centroids of two entity dicts.

    Priority:
    1. 'centroid_px': [cx, cy]  — set by scene_export.py
    2. 'bbox': [x1, y1, x2, y2] — compute centroid from corners
    Falls back to (0, 0) if neither key is present.
    """
    def _centroid(e: Dict[str, Any]) -> Tuple[float, float]:
        if "centroid_px" in e and len(e["centroid_px"]) >= 2:
            return (float(e["centroid_px"][0]), float(e["centroid_px"][1]))
        bbox = e.get("bbox", [0, 0, 0, 0])
        if len(bbox) >= 4:
            return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        return (0.0, 0.0)

    cx_a, cy_a = _centroid(entity_a)
    cx_b, cy_b = _centroid(entity_b)
    return math.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)


def build_relations(
    entities: List[Dict[str, Any]],
    proximity_threshold_px: float = 200.0,
) -> List[Dict[str, Any]]:
    """
    Build pairwise relation dicts for a list of scene entities.

    Returns relations only for pairs within proximity_threshold_px.
    All distances labelled "uncalibrated".
    """
    relations: List[Dict[str, Any]] = []
    n = len(entities)
    for i in range(n):
        for j in range(i + 1, n):
            dist = entities_distance_px(entities[i], entities[j])
            if dist <= proximity_threshold_px:
                relations.append({
                    "entity_a": entities[i].get("id", f"entity_{i}"),
                    "entity_b": entities[j].get("id", f"entity_{j}"),
                    "distance_px": round(dist, 2),
                    "distance_m": None,
                    "calibration": "uncalibrated",
                    "inside_zone": None,
                })
    return relations
