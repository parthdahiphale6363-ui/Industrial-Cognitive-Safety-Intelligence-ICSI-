"""
icsi/temporal_engine.py — Temporal Behavior & Motion Engine for ICSI Platform.

Maintains multi-frame sliding history per tracked worker ID (e.g. W-001)
and applies temporal multi-signal reasoning for:
- Fall / Collapse detection
- Lying / Collapse detection
- Prolonged Immobility detection
- Possible Sleeping / Drowsiness detection
- Abnormal / Unsafe Posture detection
"""
import logging
import math
import time
from typing import Any, Dict, List, Optional

from icsi.config import settings

logger = logging.getLogger("icsi.temporal_engine")


class WorkerFrameSnapshot:
    """Single frame state snapshot for a tracked worker."""
    def __init__(self, timestamp: float, bbox: List[float], pose_data: Dict[str, Any], zone: str = "Live Camera"):
        self.timestamp = timestamp
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.x1, self.y1, self.x2, self.y2 = bbox
        self.w = max(1.0, self.x2 - self.x1)
        self.h = max(1.0, self.y2 - self.y1)
        self.cx = (self.x1 + self.x2) / 2.0
        self.cy = (self.y1 + self.y2) / 2.0
        self.feet_y = self.y2
        self.aspect_ratio = self.w / self.h

        # Pose features
        self.torso_angle = pose_data.get("torso_angle_deg", 0.0)
        self.head_tilt = pose_data.get("head_tilt_deg", 0.0)
        self.is_horizontal = pose_data.get("is_horizontal", False)
        self.has_real_pose = bool(pose_data.get("has_real_pose", False))
        self.upper_body_only = bool(pose_data.get("upper_body_only", False))
        self.is_phone_gesture = pose_data.get("is_phone_gesture", False)
        self.has_cell_phone = pose_data.get("has_cell_phone", False)
        self.keypoints = pose_data.get("keypoints", {})
        self.zone = zone


class TemporalWorkerState:
    """Sliding history and temporal state machine for a single worker (e.g. W-001)."""

    def __init__(self, worker_id: str):
        self.worker_id = worker_id
        self.history: List[WorkerFrameSnapshot] = []
        self.max_history_seconds: float = 45.0
        self.last_event_time: float = 0.0
        self.current_event: Optional[Dict[str, Any]] = None
        self.has_fallen: bool = False
        self.fall_time: Optional[float] = None

    def add_snapshot(self, snapshot: WorkerFrameSnapshot):
        """Append frame snapshot and prune old history."""
        self.history.append(snapshot)
        cutoff = snapshot.timestamp - self.max_history_seconds
        self.history = [s for s in self.history if s.timestamp >= cutoff]

    def analyze_behavior(self, current: WorkerFrameSnapshot) -> List[Dict[str, Any]]:
        """
        Evaluate multi-signal temporal behavior rules over sliding history window.
        Returns list of detected behavior events.
        """
        if len(self.history) < 2:
            return []

        events = []

        # ── 1. FALL / COLLAPSE DETECTION ─────────────────────────────────────
        fall_event = self._evaluate_fall(current)
        if fall_event:
            self.has_fallen = True
            self.fall_time = current.timestamp
            events.append(fall_event)
        elif self.has_fallen and current.torso_angle < 35.0 and current.aspect_ratio < 0.95:
            self.has_fallen = False
            self.fall_time = None

        # ── 2. LYING / COLLAPSE DETECTION ────────────────────────────────────
        lying_event = self._evaluate_lying(current)
        if lying_event and not fall_event:
            events.append(lying_event)

        # ── 3. PROLONGED IMMOBILITY DETECTION ─────────────────────────────────
        immobility_event = self._evaluate_immobility(current, is_post_fall=self.has_fallen)
        if immobility_event and not fall_event:
            events.append(immobility_event)

        # ── 4. POSSIBLE SLEEPING / DROWSINESS ─────────────────────────────────
        sleeping_event = self._evaluate_sleeping(current)
        if sleeping_event and not fall_event and not lying_event:
            events.append(sleeping_event)

        # ── 5. ABNORMAL / UNSAFE POSTURE ──────────────────────────────────────
        posture_event = self._evaluate_posture(current)
        if posture_event and not fall_event and not lying_event:
            events.append(posture_event)

        # ── 6. CELL PHONE USAGE ──────────────────────────────────────────────
        phone_event = self._evaluate_cell_phone(current)
        if phone_event and not fall_event:
            events.append(phone_event)

        return events

    @staticmethod
    def _is_horizontal_snapshot(s: WorkerFrameSnapshot) -> bool:
        """Determine horizontal body orientation without misclassifying close-up upper-body framing."""
        if s.upper_body_only:
            return s.torso_angle > 50.0
        if s.has_real_pose:
            return s.torso_angle > 50.0 or (s.aspect_ratio > 1.35 and s.torso_angle > 35.0)
        return s.torso_angle > 50.0 or s.aspect_ratio > 1.25

    def _evaluate_fall(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """
        Multi-signal Fall Pipeline:
        1. Historical upright stance within last 3.5 seconds
        2. Rapid downward displacement of top/center of bbox
        3. Transition to horizontal posture or severe aspect ratio shift
        4. Sustained horizontal posture near ground level
        """
        if current.upper_body_only and current.torso_angle < 50.0:
            return None

        recent = [s for s in self.history if current.timestamp - s.timestamp <= 3.5]
        if len(recent) < 2:
            return None

        earliest = recent[0]
        was_upright = (earliest.torso_angle < 45.0) and (earliest.aspect_ratio < 1.15 or earliest.upper_body_only)
        now_horizontal = self._is_horizontal_snapshot(current)

        # Vertical drop speed (pixels per second)
        delta_t = max(0.1, current.timestamp - earliest.timestamp)
        drop_speed = (current.cy - earliest.cy) / delta_t
        height_ratio = current.h / max(earliest.h, 1.0)

        # Height dropped rapidly (height ratio < 0.70) or rapid downward displacement
        rapid_drop = drop_speed > (earliest.h * 0.25) or height_ratio < 0.70

        if was_upright and now_horizontal and rapid_drop:
            confidence = min(0.98, max(0.75, 0.60 + (drop_speed / max(earliest.h, 1.0)) * 0.2 + (1.0 - height_ratio) * 0.2))
            return {
                "type": "FALL",
                "severity": "EMERGENCY",
                "severity_level": 3,
                "confidence": round(confidence, 2),
                "title": "Possible Fall-Related Emergency",
                "description": f"Worker {self.worker_id} exhibited rapid downward drop and horizontal body orientation.",
                "evidence_notes": [
                    f"Rapid height drop ratio: {round(height_ratio, 2)}",
                    f"Torso angle transition: {round(earliest.torso_angle, 1)}° -> {round(current.torso_angle, 1)}°",
                    f"Downward velocity: {round(drop_speed, 1)} px/s",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    def _evaluate_lying(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate prolonged horizontal lying on ground vs sudden collapse."""
        lying_samples = [s for s in self.history if current.timestamp - s.timestamp <= 4.0 and self._is_horizontal_snapshot(s)]
        duration = len(lying_samples) * 0.3  # estimated sample interval

        if len(lying_samples) >= 3 and self._is_horizontal_snapshot(current):
            return {
                "type": "PROLONGED_LYING",
                "severity": "SAFETY_ALERT",
                "severity_level": 2,
                "confidence": 0.88,
                "title": "Prolonged Lying / Safety Alert",
                "description": f"Worker {self.worker_id} observed lying on ground for >{round(duration, 1)}s. Worker may require assistance.",
                "evidence_notes": [
                    f"Horizontal body posture sustained for {round(duration, 1)}s",
                    f"Current torso angle: {round(current.torso_angle, 1)}°",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    def _evaluate_immobility(self, current: WorkerFrameSnapshot, is_post_fall: bool) -> Optional[Dict[str, Any]]:
        """Evaluate stationary immobility over configurable window (settings.IMMOBILITY_SECONDS)."""
        window = settings.IMMOBILITY_SECONDS
        samples = [s for s in self.history if current.timestamp - s.timestamp <= window]
        if len(samples) < 3:
            return None

        # Measure max spatial drift across sample centers
        min_cx = min(s.cx for s in samples)
        max_cx = max(s.cx for s in samples)
        min_cy = min(s.cy for s in samples)
        max_cy = max(s.cy for s in samples)
        drift = math.sqrt((max_cx - min_cx) ** 2 + (max_cy - min_cy) ** 2)

        if drift < 30.0:  # <30px movement over window
            severity = "EMERGENCY" if is_post_fall else "SAFETY_ALERT"
            level = 3 if is_post_fall else 2
            title = "Possible Fall / Unresponsive Worker" if is_post_fall else "Prolonged Immobility"
            desc = f"Worker {self.worker_id} has remained immobile for >{int(window)}s."

            return {
                "type": "PROLONGED_IMMOBILITY",
                "severity": severity,
                "severity_level": level,
                "confidence": 0.90 if is_post_fall else 0.82,
                "title": title,
                "description": desc,
                "evidence_notes": [
                    f"Position drift: {round(drift, 1)}px over {int(window)}s",
                    f"Post-fall status: {is_post_fall}",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    def _evaluate_sleeping(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate possible sleeping / drowsiness based on sustained head drop and low motion."""
        window = settings.SLEEPING_CONFIRMATION_SECONDS
        samples = [s for s in self.history if current.timestamp - s.timestamp <= window]
        if len(samples) < 3:
            return None

        # Check for head tilt > 20° combined with low movement
        head_tilt_count = sum(1 for s in samples if s.head_tilt > 20.0 or s.torso_angle > 28.0)
        dx_span = max(s.cx for s in samples) - min(s.cx for s in samples)
        dy_span = max(s.cy for s in samples) - min(s.cy for s in samples)
        drift = math.hypot(dx_span, dy_span)

        # Distinguish manual task from sleep: check left and right wrist spans independently
        for wrist_name in ("left_wrist", "right_wrist"):
            pts = [
                s.keypoints.get(wrist_name)
                for s in samples
                if isinstance(s.keypoints.get(wrist_name), dict)
                and s.keypoints[wrist_name].get("conf", 0) > 0.35
            ]
            if len(pts) >= 2:
                wx_span = max(p["x"] for p in pts) - min(p["x"] for p in pts)
                wy_span = max(p["y"] for p in pts) - min(p["y"] for p in pts)
                if math.hypot(wx_span, wy_span) > 45.0:
                    return None  # Active hand movement indicates work, not sleep

        if head_tilt_count >= len(samples) * 0.60 and drift < 30.0:
            return {
                "type": "POSSIBLE_SLEEPING",
                "severity": "SAFETY_ALERT",
                "severity_level": 2,
                "confidence": 0.80,
                "title": "Possible Sleeping / Drowsiness",
                "description": f"Worker {self.worker_id} exhibits sustained forward head drop and immobility.",
                "evidence_notes": [
                    f"Sustained head tilt angle >30° for {int(window)}s",
                    f"Low movement drift: {round(drift, 1)}px",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    def _evaluate_posture(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate abnormal posture (e.g. awkward bending or dangerous body inclination)."""
        window = settings.POSTURE_CONFIRMATION_SECONDS
        samples = [s for s in self.history if current.timestamp - s.timestamp <= window]
        if len(samples) < 3:
            return None

        bending_count = sum(1 for s in samples if 30.0 <= s.torso_angle <= 65.0 and s.aspect_ratio < 1.35)
        if bending_count >= len(samples) * 0.60:
            return {
                "type": "ABNORMAL_POSTURE",
                "severity": "SAFETY_ALERT",
                "severity_level": 2,
                "confidence": 0.78,
                "title": "Abnormal / Unsafe Posture",
                "description": f"Worker {self.worker_id} exhibits sustained awkward bending posture in operational zone.",
                "evidence_notes": [
                    f"Bending torso tilt angle: {round(current.torso_angle, 1)}°",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    def _evaluate_cell_phone(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate cell phone usage via pose gesture or object detection over sliding window."""
        recent = [s for s in self.history if current.timestamp - s.timestamp <= 3.0]
        if not recent:
            return None

        gesture_count = sum(1 for s in recent if getattr(s, "is_phone_gesture", False))
        obj_count = sum(1 for s in recent if getattr(s, "has_cell_phone", False))
        has_signal = gesture_count >= max(1, len(recent) * 0.40) or obj_count >= 1

        if has_signal:
            conf = 0.95 if (gesture_count > 0 and obj_count > 0) else 0.85
            return {
                "type": "CELL_PHONE_USE",
                "severity": "SAFETY_ALERT",
                "severity_level": 2,
                "confidence": conf,
                "title": "Cell Phone Usage / Distracted Worker",
                "description": f"Worker {self.worker_id} observed using a cell phone in active operational zone.",
                "evidence_notes": [
                    f"Pose gesture: {gesture_count}/{len(recent)} frames; Object detected: {obj_count > 0}",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None


class TemporalEngine:
    """Central manager for worker temporal state tracking."""

    def __init__(self):
        self.worker_states: Dict[str, TemporalWorkerState] = {}

    def process_worker_frame(
        self, worker_id: str, bbox: List[float], pose_data: Dict[str, Any], timestamp: Optional[float] = None, zone: str = "Live Camera"
    ) -> List[Dict[str, Any]]:
        """Process a frame for a tracked worker and return detected behavioral events."""
        if timestamp is None:
            timestamp = time.time()

        if worker_id not in self.worker_states:
            self.worker_states[worker_id] = TemporalWorkerState(worker_id)

        state = self.worker_states[worker_id]
        snapshot = WorkerFrameSnapshot(timestamp, bbox, pose_data, zone)
        state.add_snapshot(snapshot)

        return state.analyze_behavior(snapshot)

    def reset(self):
        """Reset state."""
        self.worker_states.clear()


_temporal_engine_instance: Optional[TemporalEngine] = None

def get_temporal_engine() -> TemporalEngine:
    global _temporal_engine_instance
    if _temporal_engine_instance is None:
        _temporal_engine_instance = TemporalEngine()
    return _temporal_engine_instance
