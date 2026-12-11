"""
icsi/alert_cooldown.py — Event Deduplication & Cooldown Manager.

Prevents duplicate incident spam for the same worker (e.g. W-001)
during continuous detection across frames.
"""
import time
import logging
from typing import Dict, List, Any, Tuple, Optional
from icsi.config import settings

logger = logging.getLogger("icsi.alert_cooldown")


class AlertCooldownManager:
    """
    Deduplicates active safety events per worker and event type.
    Updates existing active incident with new evidence rather than creating duplicate alerts.
    """

    def __init__(self, cooldown_seconds: float = None):
        self.cooldown_seconds = cooldown_seconds or settings.ALERT_COOLDOWN
        # Map (stream_id, worker_id, event_type) -> incident_dict
        self.active_incidents: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.last_seen_map: Dict[Tuple[str, str], float] = {}

    def process_event(self, event_data: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """
        Process incoming event.
        Returns:
            (is_new_incident: bool, updated_or_new_incident: dict)
        """
        worker_id = event_data.get("worker_id", "UNKNOWN")
        event_type = event_data.get("type", "SAFETY_ALERT")
        now = event_data.get("timestamp", time.time())

        # Worker IDs are per stream (W-001 exists on every camera), so the stream is part of the key.
        key = (event_data.get("stream_id") or event_data.get("zone"), worker_id, event_type)
        last_time = self.last_seen_map.get(key, 0.0)

        if key in self.active_incidents and (now - last_time) <= self.cooldown_seconds:
            # Active incident exists within cooldown window -> append evidence, update timestamp
            existing = self.active_incidents[key]
            existing["last_updated_t"] = now
            existing["confidence"] = max(existing.get("confidence", 0.0), event_data.get("confidence", 0.0))

            new_notes = event_data.get("evidence", [])
            for note in new_notes:
                if note not in existing["evidence"]:
                    existing["evidence"].append(note)

            self.last_seen_map[key] = now
            return False, existing

        # Create new incident
        self.last_seen_map[key] = now
        incident = dict(event_data)
        incident["created_t"] = now
        incident["last_updated_t"] = now
        self.active_incidents[key] = incident
        return True, incident

    def get_all_incidents(self) -> List[Dict[str, Any]]:
        self.cleanup(max_age=300.0)
        return list(self.active_incidents.values())

    def get_emergencies(self) -> List[Dict[str, Any]]:
        return [inc for inc in self.get_all_incidents() if inc.get("severity_level") == 3]

    def get_safety_alerts(self) -> List[Dict[str, Any]]:
        return [inc for inc in self.get_all_incidents() if inc.get("severity_level") == 2]

    def get_routine_violations(self) -> List[Dict[str, Any]]:
        return [inc for inc in self.get_all_incidents() if inc.get("severity_level") == 1]

    def get_incident(self, incident_id: str) -> Optional[Dict[str, Any]]:
        for inc in self.active_incidents.values():
            if inc.get("incident_id") == incident_id:
                return inc
        return None

    def acknowledge_incident(self, incident_id: str) -> bool:
        inc = self.get_incident(incident_id)
        if inc:
            inc["status"] = "ACKNOWLEDGED"
            return True
        return False

    def dismiss_incident(self, incident_id: str) -> bool:
        inc = self.get_incident(incident_id)
        if inc:
            inc["status"] = "DISMISSED"
            return True
        return False

    def cleanup(self, max_age: float = 60.0):
        """Prune inactive incidents older than max_age."""
        now = time.time()
        to_del = [k for k, last_t in self.last_seen_map.items() if now - last_t > max_age]
        for k in to_del:
            self.last_seen_map.pop(k, None)
            self.active_incidents.pop(k, None)

    def reset_stream(self, stream_id: str) -> None:
        """Drop open incidents of one stream."""
        for k in [k for k in self.last_seen_map if k[0] == stream_id]:
            self.last_seen_map.pop(k, None)
            self.active_incidents.pop(k, None)

    def reset(self):
        """Reset state."""
        self.active_incidents.clear()
        self.last_seen_map.clear()

_cooldown_manager_instance: Optional[AlertCooldownManager] = None

def get_cooldown_manager() -> AlertCooldownManager:
    global _cooldown_manager_instance
    if _cooldown_manager_instance is None:
        _cooldown_manager_instance = AlertCooldownManager()
    return _cooldown_manager_instance
