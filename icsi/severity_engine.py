"""
icsi/severity_engine.py — Centralized Emergency Severity Engine for ICSI Platform.

Categorizes all workplace safety events into 3 standardized tiers:
- LEVEL 1 (VIOLATION, Yellow): Routine PPE compliance gaps (helmet, vest, mask, glasses)
- LEVEL 2 (SAFETY_ALERT, Orange): Unsafe behaviors, prolonged inactivity, possible sleeping, zone intrusion
- LEVEL 3 (EMERGENCY, Red): Urgent emergencies, falls, collapses, unresponsive worker post-fall
"""
from typing import Dict, Any, List

SEVERITY_LEVELS = {
    1: {"code": "VIOLATION", "label": "Routine Violation", "color": "#f59e0b", "badge_class": "pill-yellow"},
    2: {"code": "SAFETY_ALERT", "label": "Safety Alert", "color": "#f97316", "badge_class": "pill-orange"},
    3: {"code": "EMERGENCY", "label": "Urgent Emergency", "color": "#ef4444", "badge_class": "pill-red"},
}

# Mapping event types to default severity level
EVENT_SEVERITY_MAP = {
    # ── Level 1: Routine PPE Violations ──────────────────────────────────────
    "NO-Hardhat": 1,
    "NO-Vest": 1,
    "NO-Mask": 1,
    "NO-Glasses": 1,
    "PPE_VIOLATION": 1,

    # ── Level 2: Unsafe Behaviors & Safety Alerts ─────────────────────────────
    "PROLONGED_LYING": 2,
    "WORKER_DOWN": 2,
    "PROLONGED_IMMOBILITY": 2,
    "POSSIBLE_SLEEPING": 2,
    "ABNORMAL_POSTURE": 2,
    "ZONE_INTRUSION": 2,
    "CELL_PHONE_USE": 2,
    "VEHICLE_PROXIMITY": 2,
    "SAFETY_ALERT": 2,

    # ── Level 3: Urgent Emergencies ───────────────────────────────────────────
    "FALL": 3,
    "COLLAPSE": 3,
    "UNRESPONSIVE_WORKER": 3,
    "DISTRESS_CALL": 3,
    "FIRE_HAZARD": 3,
    "FLAME": 3,
    "SMOKE": 3,
    "EMERGENCY": 3,
}

class SeverityEngine:
    """Centralized severity evaluation & incident payload normalizer."""

    @staticmethod
    def classify(event_type: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Determine severity tier (1, 2, or 3) and return formatted metadata.
        """
        context = context or {}
        base_level = EVENT_SEVERITY_MAP.get(event_type, 1)

        # Contextual escalation (e.g. immobility post-fall or in high-risk zone)
        if event_type == "PROLONGED_IMMOBILITY" and context.get("is_post_fall"):
            base_level = 3
        elif event_type in ("ZONE_INTRUSION", "VEHICLE_PROXIMITY") and context.get("critical_machinery"):
            base_level = 3

        meta = SEVERITY_LEVELS[base_level]
        return {
            "level": base_level,
            "code": meta["code"],
            "label": meta["label"],
            "color": meta["color"],
            "badge_class": meta["badge_class"],
        }

    @staticmethod
    def format_incident(
        incident_id: str,
        worker_id: str,
        event_type: str,
        timestamp: float,
        camera_id: str = "CAM-01",
        zone: str = "Live Camera",
        confidence: float = 0.90,
        evidence_notes: List[str] = None,
        ppe_status: Dict[str, Any] = None,
        pose_data: Dict[str, Any] = None,
        status: str = "ACTIVE",
        context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Format standardized incident payload across all modules."""
        severity_meta = SeverityEngine.classify(event_type, context=context)

        return {
            "incident_id": incident_id,
            "worker_id": worker_id,
            "type": event_type,
            "severity": severity_meta["code"],
            "severity_level": severity_meta["level"],
            "severity_label": severity_meta["label"],
            "severity_color": severity_meta["color"],
            "timestamp": timestamp,
            "camera_id": camera_id,
            "zone": zone,
            "confidence": round(confidence, 2),
            "evidence": evidence_notes or [],
            "ppe_status": ppe_status or {},
            "pose_data": pose_data or {},
            "status": status,  # ACTIVE | ACKNOWLEDGED | DISMISSED | RESOLVED
        }
