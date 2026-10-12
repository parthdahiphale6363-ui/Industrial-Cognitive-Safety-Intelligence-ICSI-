"""
icsi/smart_alert_grouper.py — Smart Alert Grouping & Deduplication.

Groups incoming safety alerts/emergencies by (worker_id, type, zone)
within a configurable time window, so the dashboard shows one
representative card per situation rather than a flood of duplicates.

Features:
  - Sliding window deduplication
  - Count-based escalation (if a group fires N times, escalate severity)
  - Group expiry (after quiet period, group is cleared)
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("icsi.smart_alert_grouper")

# ─── Config ───────────────────────────────────────────────────────────────────
_GROUP_WINDOW_SEC    = 30     # group alerts within this window
_GROUP_EXPIRY_SEC    = 120    # clear a group after this much silence
_ESCALATE_COUNT      = 5     # escalate severity after this many fires
_MAX_GROUPS          = 200   # cap on number of active groups


class AlertGroup:
    """A deduplicated group of similar alerts."""
    __slots__ = (
        "group_id", "worker_id", "alert_type", "zone", "severity",
        "first_seen", "last_seen", "count", "latest_alert", "escalated"
    )

    def __init__(
        self,
        group_id: str,
        worker_id: str,
        alert_type: str,
        zone: str,
        severity: str,
        alert: Dict[str, Any],
    ) -> None:
        self.group_id     = group_id
        self.worker_id    = worker_id
        self.alert_type   = alert_type
        self.zone         = zone
        self.severity     = severity
        self.first_seen   = time.time()
        self.last_seen    = time.time()
        self.count        = 1
        self.latest_alert = alert
        self.escalated    = False

    def update(self, alert: Dict[str, Any]) -> bool:
        """
        Add another event to this group.
        Returns True if severity was escalated.
        """
        self.count       += 1
        self.last_seen    = time.time()
        self.latest_alert = alert

        if self.count >= _ESCALATE_COUNT and not self.escalated:
            self.severity  = self._escalate(self.severity)
            self.escalated = True
            return True
        return False

    def is_expired(self) -> bool:
        return (time.time() - self.last_seen) > _GROUP_EXPIRY_SEC

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id":    self.group_id,
            "worker_id":   self.worker_id,
            "type":        self.alert_type,
            "zone":        self.zone,
            "severity":    self.severity,
            "count":       self.count,
            "escalated":   self.escalated,
            "first_seen":  self.first_seen,
            "last_seen":   self.last_seen,
            "description": self.latest_alert.get("description", ""),
        }

    @staticmethod
    def _escalate(severity: str) -> str:
        escalation_map = {
            "SAFE":         "LOW",
            "LOW":          "MEDIUM",
            "ROUTINE":      "SAFETY_ALERT",
            "MEDIUM":       "HIGH",
            "SAFETY_ALERT": "EMERGENCY",
            "HIGH":         "EMERGENCY",
        }
        return escalation_map.get(severity.upper(), severity)


class SmartAlertGrouper:
    """
    Groups incoming alert dicts into deduplicated AlertGroup objects.

    Typical usage::

        grouper = SmartAlertGrouper()
        result = grouper.ingest(alert_dict)
        # result["is_new"] is True on first fire, False for duplicates
        active = grouper.get_active_groups()
    """

    def __init__(self) -> None:
        # key: (worker_id, alert_type, zone) → AlertGroup
        self._groups: Dict[Tuple[str, str, str], AlertGroup] = {}

    def ingest(self, alert: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single alert.

        Returns::
            {
                "is_new": bool,         # True if this is the first fire of this group
                "escalated": bool,      # True if severity was escalated
                "group": dict,          # the current group state
            }
        """
        self._prune_expired()

        worker_id  = str(alert.get("worker_id") or alert.get("id") or "unknown")
        alert_type = str(alert.get("type") or alert.get("event_type") or "UNKNOWN")
        zone       = str(alert.get("zone") or "unknown")
        severity   = str(alert.get("severity") or "MEDIUM")

        key = (worker_id, alert_type, zone)

        if key in self._groups:
            group = self._groups[key]
            # Check if the last event is within the dedup window
            if (time.time() - group.last_seen) < _GROUP_WINDOW_SEC:
                escalated = group.update(alert)
                return {"is_new": False, "escalated": escalated, "group": group.to_dict()}
            else:
                # Window expired — start a new group for this key
                pass

        # New group
        group_id = f"{alert_type}-{worker_id}-{zone}-{int(time.time())}"
        group = AlertGroup(group_id, worker_id, alert_type, zone, severity, alert)
        self._groups[key] = group

        # Enforce max groups
        if len(self._groups) > _MAX_GROUPS:
            oldest_key = min(self._groups, key=lambda k: self._groups[k].last_seen)
            del self._groups[oldest_key]

        return {"is_new": True, "escalated": False, "group": group.to_dict()}

    def get_active_groups(self) -> List[Dict[str, Any]]:
        """Return all non-expired groups sorted by severity then recency."""
        self._prune_expired()
        severity_order = {"EMERGENCY": 0, "SAFETY_ALERT": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4, "SAFE": 5}
        groups = [g.to_dict() for g in self._groups.values()]
        return sorted(
            groups,
            key=lambda g: (severity_order.get(g["severity"], 99), -g["last_seen"])
        )

    def clear(self) -> None:
        """Clear all groups (e.g., after a shift reset)."""
        self._groups.clear()

    def _prune_expired(self) -> None:
        expired = [k for k, g in self._groups.items() if g.is_expired()]
        for k in expired:
            del self._groups[k]


# ─── Singleton ───────────────────────────────────────────────────────────────

_grouper_instance: Optional[SmartAlertGrouper] = None


def get_alert_grouper() -> SmartAlertGrouper:
    global _grouper_instance
    if _grouper_instance is None:
        _grouper_instance = SmartAlertGrouper()
    return _grouper_instance
