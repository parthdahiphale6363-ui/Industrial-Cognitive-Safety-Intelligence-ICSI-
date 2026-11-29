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

logger = logging.getLogger("icsi.incident_engine")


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

    def process_frame_workers(
        self,
        image: Optional[np.ndarray],
        tracked_workers: List[Dict[str, Any]],
        zone: str = "Live Camera",
        frame_id: int = 0,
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
        now = time.time()
        routine_violations = []
        safety_alerts = []
        active_emergencies = []

        processed_workers = []

        for worker in tracked_workers:
            worker_id = worker.get("worker_id", f"W-{worker.get('track_id', '000')}")
            bbox = worker.get("bbox", [0, 0, 0, 0])

            # 1. Pose estimation
            pose_data = self.pose_estimator.estimate_pose(image, bbox)
            if worker.get("has_cell_phone"):
                pose_data["has_cell_phone"] = True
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
                is_new, record = self.cooldown_manager.process_event(viol_incident)
                if is_new:
                    routine_violations.append(record)

            # 3. Temporal Behavior Reasoning (Level 2 & Level 3)
            behavior_events = self.temporal_engine.process_worker_frame(
                worker_id=worker_id,
                bbox=bbox,
                pose_data=pose_data,
                timestamp=now,
                zone=zone,
            )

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
                is_new, record = self.cooldown_manager.process_event(inc_payload)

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
                elif b_type == "CELL_PHONE_USE":
                    risk_badges.append("CELL_PHONE")
                elif b_type == "POSSIBLE_SLEEPING":
                    risk_badges.append("SLEEPING")
                elif b_type == "PROLONGED_IMMOBILITY":
                    risk_badges.append("UNRESPONSIVE" if b_ev.get("severity") == "EMERGENCY" else "IMMOBILE")
            worker["risk_badges"] = risk_badges
            processed_workers.append(worker)

        worker_boxes = [w.get("bbox", []) for w in tracked_workers if w.get("bbox")]
        fire_res = (
            self.fire_detector.detect(image, exclude_bboxes=worker_boxes)
            if image is not None
            else {"has_fire": False}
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
                    f"Active fire/smoke: {fire_res.get('flame_pixels', 0)}px ({fire_res.get('area_pct', 0)}% of zone)"
                ],
                ppe_status={},
                pose_data={},
            )
            is_new, record = self.cooldown_manager.process_event(fire_payload)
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
