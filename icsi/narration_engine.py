"""
icsi/narration_engine.py — Template-based incident narration from measured values only.

Generates human-readable sentences describing safety incidents using ONLY
data that was actually measured/detected by the system. Never invents facts.
"""
import logging
from datetime import datetime
from typing import Any, Dict

logger = logging.getLogger("icsi.narration_engine")


def build_narration(incident: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build a narration sentence from an incident dict using only measured values.

    Parameters:
        incident: dict containing any subset of:
            - timestamp (float epoch or ISO string)
            - zone (str)
            - worker_id (str)
            - type (str, e.g. FALL, PROLONGED_IMMOBILITY, CELL_PHONE_USE, etc.)
            - severity (str)
            - severity_level (int, 1-3)
            - evidence (list of str) or evidence_notes (list of str)
            - ppe_status (dict)
            - pose_data (dict with torso_angle_deg, head_tilt_deg, etc.)
            - missing_ppe (list of str)
            - confidence (float 0-1)
            - regulations (list of dict with "content" key) — OSHA citations

    Returns:
        {"text": str, "facts": dict} where facts contains the extracted values used.
        On error returns {"text": "", "facts": {}}.
    """
    try:
        facts: Dict[str, Any] = {}
        parts: list = []

        # Time
        ts = incident.get("timestamp")
        if ts is not None:
            try:
                if isinstance(ts, (int, float)):
                    time_str = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
                else:
                    time_str = str(ts)
                parts.append(time_str)
                facts["time"] = time_str
            except Exception:
                pass

        # Zone
        zone = incident.get("zone")
        if zone:
            parts.append(str(zone))
            facts["zone"] = zone

        # Worker ID
        worker_id = incident.get("worker_id")
        if worker_id:
            parts.append(worker_id)
            facts["worker_id"] = worker_id

        # Incident type description
        event_type = incident.get("type", "")
        type_desc = _event_type_to_description(event_type)
        if type_desc:
            parts.append(type_desc)
            facts["event_type"] = event_type

        # Build the header
        header = ", ".join(parts) + "." if parts else ""

        # Evidence details
        detail_parts: list = []

        # Torso angle from pose_data
        pose_data = incident.get("pose_data") or {}
        torso_angle = pose_data.get("torso_angle_deg")
        if torso_angle is not None:
            try:
                angle_val = round(float(torso_angle), 1)
                if angle_val > 50:
                    detail_parts.append(f"Torso angle: {angle_val}° (horizontal)")
                elif angle_val > 30:
                    detail_parts.append(f"Torso angle: {angle_val}° (inclined)")
                else:
                    detail_parts.append(f"Torso angle: {angle_val}° (upright)")
                facts["torso_angle_deg"] = angle_val
            except (ValueError, TypeError):
                pass

        # Head tilt
        head_tilt = pose_data.get("head_tilt_deg")
        if head_tilt is not None:
            try:
                tilt_val = round(float(head_tilt), 1)
                if tilt_val > 28:
                    detail_parts.append(f"Head tilt: {tilt_val}° (forward drop)")
                    facts["head_tilt_deg"] = tilt_val
            except (ValueError, TypeError):
                pass

        # Evidence notes
        evidence = incident.get("evidence") or incident.get("evidence_notes") or []
        for note in evidence[:3]:  # cap at 3
            if isinstance(note, str) and note.strip():
                detail_parts.append(note.strip())
        if evidence:
            facts["evidence_count"] = len(evidence)

        # Missing PPE
        missing_ppe = incident.get("missing_ppe") or []
        if missing_ppe:
            items_str = ", ".join(str(m) for m in missing_ppe[:5])
            detail_parts.append(f"Missing PPE: {items_str}")
            facts["missing_ppe"] = list(missing_ppe)

        # Severity
        severity_level = incident.get("severity_level")
        if severity_level is not None:
            detail_parts.append(f"Level {severity_level}")
            facts["severity_level"] = severity_level

        # Confidence
        confidence = incident.get("confidence")
        if confidence is not None:
            try:
                conf_val = round(float(confidence), 2)
                facts["confidence"] = conf_val
            except (ValueError, TypeError):
                pass

        # OSHA citation
        regulations = incident.get("regulations") or []
        osha_refs = []
        for reg in regulations[:2]:
            if isinstance(reg, dict):
                content = reg.get("content", "")
            elif isinstance(reg, str):
                content = reg
            else:
                continue
            if content:
                osha_refs.append(content[:120])
        if osha_refs:
            detail_parts.append("Reference: " + "; ".join(osha_refs))
            facts["osha_references"] = osha_refs

        details = "; ".join(detail_parts) + "." if detail_parts else ""
        text = " ".join(filter(None, [header, details])).strip()

        return {"text": text, "facts": facts}

    except Exception as e:
        logger.warning(f"Narration build failed: {e}")
        return {"text": "", "facts": {}}


def _event_type_to_description(event_type: str) -> str:
    """Map event type codes to human-readable descriptions."""
    mapping = {
        "FALL": "possible fall detected",
        "COLLAPSE": "possible collapse detected",
        "PROLONGED_LYING": "prolonged lying on ground",
        "WORKER_DOWN": "worker down on the floor",
        "PROLONGED_IMMOBILITY": "prolonged immobility detected",
        "POSSIBLE_SLEEPING": "possible sleeping or drowsiness",
        "ABNORMAL_POSTURE": "abnormal posture detected",
        "CELL_PHONE_USE": "cell phone usage detected",
        "ZONE_INTRUSION": "zone intrusion",
        "VEHICLE_PROXIMITY": "vehicle proximity hazard",
        "PPE_VIOLATION": "PPE violation",
        "FIRE": "fire or smoke hazard detected",
        "DISTRESS_CALL": "distress call detected",
        "UNRESPONSIVE_WORKER": "unresponsive worker",
    }
    desc = mapping.get(event_type, "")
    if not desc and event_type:
        # Handle NO-Hardhat style PPE events
        if event_type.startswith("NO-") or event_type.startswith("no_"):
            desc = f"missing {event_type.replace('NO-', '').replace('no_', '').lower()}"
    return desc
