"""
icsi/activity_labeler.py — Worker activity classification from pose and motion data.

Assigns one of: standing, walking, bending, crouching, lying, still, unknown.
Labels are HINTS derived from measured values. They are NOT certified
classifications and should not be used as the sole basis for safety decisions.

Motion thresholds are relative to the person's bounding-box height (not pixels)
to be resolution-independent.
"""
import logging
import math
from typing import Any, Dict, List, Optional

logger = logging.getLogger("icsi.activity_labeler")

# Activity labels
STANDING = "standing"
WALKING = "walking"
BENDING = "bending"
CROUCHING = "crouching"
LYING = "lying"
STILL = "still"
UNKNOWN = "unknown"

# Thresholds (relative to bbox height unless noted)
_MIN_HISTORY_FOR_MOTION = 3  # minimum snapshots to assess motion
_WALKING_DRIFT_RATIO = 0.08  # cx drift / bbox_height to count as walking
_STILL_DRIFT_RATIO = 0.02    # below this = still
_LYING_TORSO_ANGLE = 50.0    # degrees
_LYING_ASPECT_RATIO = 1.20   # w/h
_BENDING_TORSO_MIN = 30.0    # degrees
_BENDING_TORSO_MAX = 65.0    # degrees
_CROUCHING_ASPECT_MIN = 0.80
_CROUCHING_ASPECT_MAX = 1.15
_CROUCHING_HEIGHT_RATIO = 0.65  # current_h / initial_h


def label_activity(
    track_state: Dict[str, Any],
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Classify a worker's current activity from tracking state and history.

    Parameters:
        track_state: dict with any subset of:
            - torso_angle (float, degrees, 0=upright 90=horizontal)
            - aspect_ratio (float, bbox w/h)
            - h (float, bbox height in pixels)
            - cx, cy (float, bbox center)
            - is_horizontal (bool)
            - keypoints (dict)
        history: optional list of previous track_state dicts (oldest first).
            Each should have at least cx, cy, h fields.

    Returns:
        One of: standing, walking, bending, crouching, lying, still, unknown.
        Returns "unknown" when insufficient data is available.
    """
    try:
        torso_angle = _safe_float(track_state.get("torso_angle"))
        aspect_ratio = _safe_float(track_state.get("aspect_ratio"))
        is_horizontal = track_state.get("is_horizontal", False)
        bbox_h = _safe_float(track_state.get("h"))

        # Insufficient data check
        if torso_angle is None and aspect_ratio is None:
            return UNKNOWN

        # 1. Lying detection (highest priority — safety critical)
        if is_horizontal:
            return LYING
        if torso_angle is not None and torso_angle > _LYING_TORSO_ANGLE:
            return LYING
        if aspect_ratio is not None and aspect_ratio > _LYING_ASPECT_RATIO:
            return LYING

        # 2. Bending detection
        if torso_angle is not None and _BENDING_TORSO_MIN <= torso_angle <= _BENDING_TORSO_MAX:
            if aspect_ratio is None or aspect_ratio < _LYING_ASPECT_RATIO:
                return BENDING

        # 3. Crouching detection (low height + moderate aspect ratio)
        if aspect_ratio is not None and _CROUCHING_ASPECT_MIN <= aspect_ratio <= _CROUCHING_ASPECT_MAX:
            if history and len(history) >= 2 and bbox_h is not None:
                initial_h = _safe_float(history[0].get("h"))
                if initial_h and initial_h > 0 and (bbox_h / initial_h) < _CROUCHING_HEIGHT_RATIO:
                    return CROUCHING

        # 4. Motion-based classification (walking vs standing vs still)
        if history and len(history) >= _MIN_HISTORY_FOR_MOTION and bbox_h is not None and bbox_h > 0:
            drift = _compute_drift(track_state, history)
            drift_ratio = drift / bbox_h

            if drift_ratio >= _WALKING_DRIFT_RATIO:
                return WALKING
            elif drift_ratio <= _STILL_DRIFT_RATIO:
                return STILL
            else:
                return STANDING

        # 5. Default: standing if upright, unknown otherwise
        if torso_angle is not None and torso_angle < _BENDING_TORSO_MIN:
            return STANDING

        return UNKNOWN

    except Exception as e:
        logger.warning(f"Activity labeling failed: {e}")
        return UNKNOWN


def _compute_drift(current: Dict[str, Any], history: List[Dict[str, Any]]) -> float:
    """Compute max center-x drift across recent history."""
    try:
        cx_curr = _safe_float(current.get("cx"))
        if cx_curr is None:
            return 0.0

        cx_values = [cx_curr]
        for snap in history[-10:]:  # last 10 snapshots
            cx_val = _safe_float(snap.get("cx"))
            if cx_val is not None:
                cx_values.append(cx_val)

        if len(cx_values) < 2:
            return 0.0

        return max(cx_values) - min(cx_values)
    except Exception:
        return 0.0


def _safe_float(val: Any) -> Optional[float]:
    """Safely convert a value to float, returning None on failure."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
