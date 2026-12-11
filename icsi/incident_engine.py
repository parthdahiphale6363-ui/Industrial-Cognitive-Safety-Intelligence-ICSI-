"""
icsi/incident_engine.py — Centralized Workplace Safety Incident Pipeline.

Integrates:
- YOLO + ByteTrack tracked workers
- Pose Estimation Layer (icsi/pose_estimator.py)
- Temporal Behavior Engine (icsi/temporal_engine.py)
- Emergency Severity Engine (icsi/severity_engine.py)
- Event Deduplication & Cooldown (icsi/alert_cooldown.py)
- Evidence & Event Store Persistence (icsi/events/store.py)
- AlertProvider Notifications (icsi/alert_provider.py)
"""
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from icsi.alert_cooldown import get_cooldown_manager
from icsi.alert_provider import get_alert_registry
from icsi.events.store import get_event_store
from icsi.fire_detector import get_fire_detector
from icsi.pose_estimator import get_pose_estimator
from icsi.severity_engine import SeverityEngine
from icsi.temporal_engine import get_temporal_engine
from icsi.vision_confirm import get_vision_confirmer

logger = logging.getLogger("icsi.incident_engine")

# UI rule toggle that controls each behaviour event type (events not listed are always on).
BEHAVIOR_RULE_KEYS = {
    "FALL": "fall_detection",
    "PROLONGED_LYING": "fall_detection",
    "WORKER_DOWN": "fall_detection",
    "POSSIBLE_SLEEPING": "sleeping",
    "PROLONGED_IMMOBILITY": "unresponsive",
    "CELL_PHONE_USE": "cell_phone",
    "ABNORMAL_POSTURE": "posture",
}

# Rules that stay off unless a request turns them on. Posture (sustained torso tilt) also matches
# crouching, lifting and sitting up, so it is an ergonomics hint, not a default violation.
DEFAULT_OFF_RULES = {"posture"}


def _rule_enabled(rules: Optional[Dict[str, Any]], key: str) -> bool:
    if rules and key in rules:
        return bool(rules[key])
    return key not in DEFAULT_OFF_RULES


class MotionEnergyEstimator:
    """
    Per-worker image motion between consecutive frames of a stream, with camera pan removed.

    Consecutive grayscale frames (downscaled to ANALYSIS_WIDTH) are aligned by phase
    correlation; the mean absolute difference inside each worker box (0..1) measures how
    much that worker is moving. It does not depend on pose keypoints, which are unreliable
    in unusual postures (e.g. head resting on folded arms). On the bundled footage a
    sleeping worker scores ~0.010-0.025 and people doing manual work ~0.03-0.08.
    """

    ANALYSIS_WIDTH = 320
    MAX_GAP_SECONDS = 2.0

    def __init__(self):
        self._prev: Dict[str, Any] = {}   # stream -> (gray, timestamp)

    def update(self, stream_id: str, image: Optional[np.ndarray], boxes: List[List[float]], timestamp: float) -> List[Optional[float]]:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return [None] * len(boxes)
        try:
            import cv2
        except ImportError:
            return [None] * len(boxes)
        h, w = image.shape[:2]
        scale = min(1.0, self.ANALYSIS_WIDTH / float(w))
        small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        gray = (cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small).astype(np.float32)

        prev = self._prev.get(stream_id)
        self._prev[stream_id] = (gray, timestamp)
        if prev is None or prev[0].shape != gray.shape or not (0 < timestamp - prev[1] <= self.MAX_GAP_SECONDS):
            return [None] * len(boxes)

        prev_gray = prev[0]
        try:
            (dx, dy), response = cv2.phaseCorrelate(prev_gray, gray)
        except cv2.error:
            dx, dy, response = 0.0, 0.0, 0.0
        if response > 0.1 and (abs(dx) > 0.5 or abs(dy) > 0.5):
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            prev_gray = cv2.warpAffine(prev_gray, m, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        diff = np.abs(gray - prev_gray)

        out: List[Optional[float]] = []
        gh, gw = gray.shape[:2]
        for b in boxes:
            x1, y1 = max(0, int(b[0] * scale)), max(0, int(b[1] * scale))
            x2, y2 = min(gw, int(b[2] * scale)), min(gh, int(b[3] * scale))
            roi = diff[y1:y2, x1:x2]
            out.append(round(float(roi.mean()) / 255.0, 5) if roi.size >= 16 else None)
        return out

    def reset(self, stream_id: Optional[str] = None) -> None:
        if stream_id is None:
            self._prev.clear()
        else:
            self._prev.pop(stream_id, None)


class IncidentEngine:
    """
    Central pipeline for analyzing worker detections, pose estimations,
    temporal behaviors, severity classification, deduplication, and evidence generation.
    """

    def __init__(self):
        self.pose_estimator = get_pose_estimator()
        self.temporal_engine = get_temporal_engine()
        self.cooldown_manager = get_cooldown_manager()
        self.alert_registry = get_alert_registry()
        self.fire_detector = get_fire_detector()
        self.motion_estimator = MotionEnergyEstimator()

    def process_frame_workers(
        self,
        image: Optional[np.ndarray],
        tracked_workers: List[Dict[str, Any]],
        zone: str = "Live Camera",
        frame_id: int = 0,
        timestamp: Optional[float] = None,
        rules: Optional[Dict[str, Any]] = None,
        temporal_engine: Optional[Any] = None,
        stream_id: Optional[str] = None,
        media_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Process frame workers with pose estimation, temporal reasoning, and incident handling.

        Returns:
            {
                "active_emergencies": [...],
                "safety_alerts": [...],
                "routine_violations": [...],
                "processed_workers": [...],
                "summary": {"workers": int, "violations": int, "alerts": int, "emergencies": int}
            }
        """
        # Frame capture time; defaults to wall clock for live streams. Recorded video and
        # replays pass the frame's own time so temporal reasoning uses real elapsed time.
        now = time.time() if timestamp is None else float(timestamp)
        # Per-source state: behaviour history, motion reference frame, fire evidence and
        # alert de-duplication are all keyed by stream so sources never mix.
        stream = stream_id or zone
        temporal = temporal_engine or self.temporal_engine

        def dedupe(payload: Dict[str, Any]):
            payload["stream_id"] = stream
            if media_time is not None:
                payload["media_time"] = round(float(media_time), 2)
            return self.cooldown_manager.process_event(payload)

        routine_violations = []
        safety_alerts = []
        active_emergencies = []

        processed_workers = []
        # Local vision-model second opinion (sleep with eyes closed): live streams only, see
        # icsi.vision_confirm for why recorded video is excluded.
        vision = get_vision_confirmer() if media_time is None and image is not None and _rule_enabled(rules, "sleeping") else None
        if vision is not None and not vision.available():
            vision = None
        motion = self.motion_estimator.update(stream, image, [w.get("bbox", [0, 0, 0, 0]) for w in tracked_workers], now)

        for w_idx, worker in enumerate(tracked_workers):
            worker_id = worker.get("worker_id", f"W-{worker.get('track_id', '000')}")
            bbox = worker.get("bbox", [0, 0, 0, 0])

            # 1. Pose estimation
            pose_data = self.pose_estimator.estimate_pose(image, bbox)
            if worker.get("has_cell_phone"):
                pose_data["has_cell_phone"] = True
            pose_data["motion_energy"] = motion[w_idx]
            if image is not None:
                pose_data["frame_h"], pose_data["frame_w"] = image.shape[:2]
            worker["pose_data"] = pose_data

            # Filter out low-confidence static background objects (e.g., empty car seats/chairs)
            is_low_conf = worker.get("confidence", 0.0) < 0.55
            if self.pose_estimator.model_loaded and not pose_data.get("has_real_pose", True) and is_low_conf:
                logger.info(f"Filtered false-positive object detection (no human pose): {worker_id}")
                continue

            # 2. Routine PPE Violations (Level 1)
            missing_ppe = worker.get("missing_ppe", [])
            if missing_ppe and not worker.get("compliant", True):
                viol_incident = SeverityEngine.format_incident(
                    incident_id=f"INC-{int(now * 1000)}-{worker_id}-PPE",
                    worker_id=worker_id,
                    event_type="PPE_VIOLATION",
                    timestamp=now,
                    zone=zone,
                    confidence=worker.get("confidence", 0.85),
                    evidence_notes=[f"Missing PPE: {', '.join(missing_ppe)}"],
                    ppe_status=worker.get("ppe_status", {}),
                    pose_data=pose_data,
                )
                is_new, record = dedupe(viol_incident)
                if is_new:
                    routine_violations.append(record)
                    self._persist_to_event_store(record)

            # 3. Temporal Behavior Reasoning (Level 2 & Level 3)
            behavior_events = temporal.process_worker_frame(
                worker_id=worker_id,
                bbox=bbox,
                pose_data=pose_data,
                timestamp=now,
                zone=zone,
            )
            if vision is not None:
                behavior_events += self._vision_events(vision, temporal, stream, worker_id, now, image, bbox, behavior_events)
            # Temporal state always updates; only events for disabled rules are suppressed.
            behavior_events = [
                ev for ev in behavior_events
                if _rule_enabled(rules, BEHAVIOR_RULE_KEYS.get(ev.get("type", ""), ""))
            ]

            for b_event in behavior_events:
                severity_level = b_event.get("severity_level", 2)
                event_type = b_event.get("type", "BEHAVIOR_ALERT")

                inc_payload = SeverityEngine.format_incident(
                    incident_id=f"INC-{int(now * 1000)}-{worker_id}-{event_type}",
                    worker_id=worker_id,
                    event_type=event_type,
                    timestamp=now,
                    zone=zone,
                    confidence=b_event.get("confidence", 0.85),
                    evidence_notes=b_event.get("evidence_notes", []),
                    ppe_status=worker.get("ppe_status", {}),
                    pose_data=pose_data,
                    context={"is_post_fall": severity_level == 3 or b_event.get("severity") == "EMERGENCY"},
                )

                # Deduplicate and alert dispatch
                is_new, record = dedupe(inc_payload)

                if severity_level == 3:
                    active_emergencies.append(record)
                    if is_new:
                        self.alert_registry.dispatch_all(record)
                        self._persist_to_event_store(record)
                elif severity_level == 2:
                    safety_alerts.append(record)
                    if is_new:
                        self.alert_registry.dispatch_all(record)
                        self._persist_to_event_store(record)

            worker["behavior_events"] = behavior_events
            risk_badges = []
            for b_ev in behavior_events:
                b_type = b_ev.get("type", "")
                if b_type in ("FALL", "PROLONGED_LYING"):
                    risk_badges.append("FALLEN")
                elif b_type == "WORKER_DOWN":
                    risk_badges.append("DOWN")
                elif b_type == "CELL_PHONE_USE":
                    risk_badges.append("CELL_PHONE")
                elif b_type == "POSSIBLE_SLEEPING":
                    risk_badges.append("SLEEPING")
                elif b_type == "PROLONGED_IMMOBILITY":
                    risk_badges.append("UNRESPONSIVE" if b_ev.get("severity") == "EMERGENCY" else "IMMOBILE")
            worker["risk_badges"] = risk_badges
            processed_workers.append(worker)

        # Workers that just dropped and then left the bottom of the view (fell out of sight).
        if image is not None and _rule_enabled(rules, "fall_detection") and hasattr(temporal, "check_unseen"):
            seen = {w.get("worker_id") for w in tracked_workers}
            for ev in temporal.check_unseen(now, seen, float(image.shape[0])):
                inc_payload = SeverityEngine.format_incident(
                    incident_id=f"INC-{int(now * 1000)}-{ev['worker_id']}-FALL",
                    worker_id=ev["worker_id"],
                    event_type="FALL",
                    timestamp=now,
                    zone=zone,
                    confidence=ev.get("confidence", 0.8),
                    evidence_notes=ev.get("evidence_notes", []),
                    ppe_status={},
                    pose_data={},
                    context={"is_post_fall": True},
                )
                is_new, record = dedupe(inc_payload)
                active_emergencies.append(record)
                if is_new:
                    self.alert_registry.dispatch_all(record)
                    self._persist_to_event_store(record)

        worker_boxes = [w.get("bbox", []) for w in tracked_workers if w.get("bbox")]
        fire_res = (
            self.fire_detector.detect(image, exclude_bboxes=worker_boxes, stream_id=stream, timestamp=now)
            if image is not None and _rule_enabled(rules, "fire")
            else {"has_fire": False, "status": "DISABLED" if not _rule_enabled(rules, "fire") else "NO_FIRE"}
        )
        if fire_res.get("has_fire"):
            fire_payload = SeverityEngine.format_incident(
                incident_id=f"INC-{int(now * 1000)}-FIRE",
                worker_id="ZONE",
                event_type="FIRE_HAZARD",
                timestamp=now,
                zone=zone,
                confidence=fire_res.get("confidence", 0.90),
                evidence_notes=[
                    f"Flickering flame region: {fire_res.get('flame_pixels', 0)}px ({fire_res.get('area_pct', 0)}% of frame), "
                    f"confirmed over consecutive frames"
                ],
                ppe_status={},
                pose_data={},
            )
            is_new, record = dedupe(fire_payload)
            active_emergencies.append(record)
            if is_new:
                self.alert_registry.dispatch_all(record)
                self._persist_to_event_store(record)

        return {
            "active_emergencies": active_emergencies,
            "safety_alerts": safety_alerts,
            "routine_violations": routine_violations,
            "processed_workers": processed_workers,
            "fire_hazard": fire_res,
            "summary": {
                "workers": len(processed_workers),
                "violations": len(routine_violations),
                "alerts": len(safety_alerts),
                "emergencies": len(active_emergencies),
            },
        }

    @staticmethod
    def _vision_events(vision, temporal, stream, worker_id, now, image, bbox, rule_events) -> List[Dict[str, Any]]:
        """Feed the vision confirmer; its sleeping event is used only if the rules did not raise one."""
        state = getattr(temporal, "worker_states", {}).get(worker_id)
        if state is None or not state.history:
            return []
        recent = [s.motion_energy for s in state.history if now - s.timestamp <= vision.STILL_SECONDS]
        is_down = state.has_fallen or state._is_down(state.history[-1])
        events = vision.observe(stream, worker_id, now, image, bbox, recent, is_down)
        if any(e.get("type") == "POSSIBLE_SLEEPING" for e in rule_events):
            return []
        for e in events:
            e.setdefault("zone", state.history[-1].zone)
        return events

    def reset_stream(self, stream_id: str) -> None:
        """Forget per-stream motion, fire and open-incident state (source changed or seeked)."""
        self.motion_estimator.reset(stream_id)
        get_vision_confirmer().reset_stream(stream_id)
        if hasattr(self.fire_detector, "reset"):
            self.fire_detector.reset(stream_id)
        self.cooldown_manager.reset_stream(stream_id)

    def _persist_to_event_store(self, incident: Dict[str, Any]):
        """Persist incident record to SQLite/SQLAlchemy hash-chain event store."""
        try:
            store = get_event_store()
            data = {
                "event_type": incident["type"],
                "start_t": incident["timestamp"],
                "track_ids": [incident["worker_id"]],
                "zone": incident["zone"],
                "severity": incident["severity"],
                "confidence": incident["confidence"],
                "source": "incident_engine",
                "description": (
                    f"{incident.get('severity_label', 'Incident')}: "
                    f"{incident.get('type')} on worker {incident['worker_id']}"
                ),
            }
            store.create_event(data)
        except Exception as e:
            logger.warning(f"Event store persistence notice ({e})")


_incident_engine_instance: Optional[IncidentEngine] = None

def get_incident_engine() -> IncidentEngine:
    global _incident_engine_instance
    if _incident_engine_instance is None:
        _incident_engine_instance = IncidentEngine()
    return _incident_engine_instance
