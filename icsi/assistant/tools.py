"""
icsi/assistant/tools.py — Tools available to the Groq Interactive Assistant.
"""
from typing import Dict, Any, List
from icsi.events.store import get_event_store
from icsi.tracker import get_tracker

# The EventStore holds two severity vocabularies: YOLO / condition-monitor events use
# LOW/MEDIUM/HIGH/CRITICAL, IncidentEngine events use VIOLATION/SAFETY_ALERT/EMERGENCY
# (SeverityEngine levels 1/2/3). Requests in either vocabulary match both.
SEVERITY_ALIASES: Dict[str, List[str]] = {
    "LOW": ["LOW", "VIOLATION"],
    "VIOLATION": ["LOW", "VIOLATION"],
    "MEDIUM": ["MEDIUM", "SAFETY_ALERT"],
    "SAFETY_ALERT": ["MEDIUM", "SAFETY_ALERT"],
    "HIGH": ["HIGH"],
    "CRITICAL": ["CRITICAL", "EMERGENCY"],
    "EMERGENCY": ["CRITICAL", "EMERGENCY"],
}
HIGH_RISK_SEVERITIES = ["HIGH", "CRITICAL", "EMERGENCY"]
MAX_TOOL_RESULTS = 50


def query_events(video_id: str = None, event_type: str = None, severity: str = None) -> List[Dict[str, Any]]:
    """Query safety events from the EventStore (most recent first, filters applied in the database)."""
    store = get_event_store()
    if not store:
        return []

    severities = None
    if severity:
        sev = str(severity).strip().upper()
        severities = SEVERITY_ALIASES.get(sev, [sev])

    return store.query_events(
        video_id=video_id or None,
        event_type=event_type or None,
        severity=severities,
        limit=MAX_TOOL_RESULTS,
    )

def reset_tracker() -> str:
    """Resets the bounding box tracker."""
    from icsi.temporal_engine import get_temporal_engine
    tracker = get_tracker()
    tracker.reset()
    get_temporal_engine().reset()
    return "Tracker has been reset successfully."

def get_site_summary() -> str:
    """Returns a general site safety summary over all stored events."""
    store = get_event_store()
    if not store:
        return "No data available."

    counts = store.count_events_by_severity()
    total_count = sum(counts.values())
    high_risk_count = sum(counts.get(s, 0) for s in HIGH_RISK_SEVERITIES)

    return f"Site Summary: {total_count} total events, {high_risk_count} high-risk events."

# Map of available functions
AVAILABLE_FUNCTIONS = {
    "query_events": query_events,
    "reset_tracker": reset_tracker,
    "get_site_summary": get_site_summary
}

# Tool schemas for Groq API
GROQ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_events",
            "description": "Query safety events based on optional filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "event_type": {"type": "string"},
                    "severity": {"type": "string"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "reset_tracker",
            "description": "Reset the worker bounding box tracker. Use this if tracking goes wrong.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_site_summary",
            "description": "Get a brief summary of site safety events and risk levels.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]
