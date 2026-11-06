"""
icsi/narration_hooks.py — Lightweight hooks for Narration + Activity Labeling.

Executed only when ICSI_NARRATION_ENABLED="true".
All operations are non-blocking, non-destructive, and wrapped in try/except.
"""
import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger("icsi.narration_hooks")


def is_narration_enabled() -> bool:
    """Return True if the ICSI_NARRATION_ENABLED flag is active."""
    return os.environ.get("ICSI_NARRATION_ENABLED", "").strip().lower() in ("true", "1", "yes")


def is_ai_layer_enabled() -> bool:
    """Return True if the ICSI_AI_LAYER_ENABLED flag is active."""
    return os.environ.get("ICSI_AI_LAYER_ENABLED", "").strip().lower() in ("true", "1", "yes")


def apply_narration_hooks(
    processed_workers: List[Dict[str, Any]],
    active_emergencies: List[Dict[str, Any]],
    safety_alerts: List[Dict[str, Any]],
    routine_violations: List[Dict[str, Any]],
    tracker_history: Any = None,
) -> None:
    """
    Attach narration to incidents and activity_label to workers.
    Mutates dicts by adding new optional keys ONLY. Never deletes or alters existing keys.
    """
    if not is_narration_enabled() and not is_ai_layer_enabled():
        return

    try:
        from icsi.activity_labeler import label_activity
        from icsi.narration_engine import build_narration
        from icsi.narration_routes import cache_incident

        # 1. Attach activity_label to workers
        for worker in processed_workers:
            try:
                pose_data = worker.get("pose_data") or {}
                track_state = {
                    "torso_angle": pose_data.get("torso_angle_deg"),
                    "aspect_ratio": pose_data.get("aspect_ratio") or worker.get("aspect_ratio"),
                    "h": pose_data.get("height_px"),
                    "is_horizontal": pose_data.get("is_horizontal", False),
                    "keypoints": pose_data.get("keypoints", {}),
                }
                bbox = worker.get("bbox")
                if bbox and len(bbox) == 4:
                    track_state["cx"] = (bbox[0] + bbox[2]) / 2.0
                    track_state["cy"] = (bbox[1] + bbox[3]) / 2.0
                    if not track_state["h"]:
                        track_state["h"] = max(1.0, bbox[3] - bbox[1])

                trail = worker.get("trail") or []
                history_snaps = [{"cx": p.get("x", 0), "cy": p.get("y", 0), "h": track_state["h"]} for p in trail]
                worker["activity_label"] = label_activity(track_state, history=history_snaps)
            except Exception as e:
                logger.warning(f"Failed to label activity for worker: {e}")

        # 2. Attach narration and cache incidents
        for inc_list in (active_emergencies, safety_alerts, routine_violations):
            for inc in inc_list:
                try:
                    inc_id = inc.get("incident_id")
                    narration = build_narration(inc)
                    inc["narration"] = narration
                    if inc_id:
                        cache_incident(inc_id, inc)
                        if is_ai_layer_enabled():
                            from icsi.ai_layer.queue_worker import get_queue_worker
                            ai_res = get_queue_worker().get_result(inc_id)
                            if ai_res:
                                inc["ai_verdict"] = ai_res.get("verdict")
                                inc["ai_description"] = ai_res.get("reason")
                                inc["ai_model"] = ai_res.get("model")
                            else:
                                get_queue_worker().enqueue(inc)
                except Exception as e:
                    logger.warning(f"Failed to build narration for incident: {e}")

    except Exception as e:
        logger.warning(f"apply_narration_hooks global error: {e}")

