"""
icsi/assistant/tools.py — Tools available to the Groq Interactive Assistant.
"""
from typing import Dict, Any, List
from icsi.events.store import get_event_store
from icsi.tracker import get_tracker

def query_events(video_id: str = None, event_type: str = None, severity: str = None) -> List[Dict[str, Any]]:
    """Query safety events from the EventStore."""
    store = get_event_store()
    if not store:
        return []
        
    events = store.query_events() # get all
    
    filtered = []
    for e in events:
        if video_id and e.get("video_id") != video_id:
            continue
        if event_type and e.get("event_type") != event_type:
            continue
        if severity and e.get("severity") != severity:
            continue
        filtered.append(e)
        
    return filtered

def reset_tracker() -> str:
    """Resets the bounding box tracker."""
    tracker = get_tracker()
    tracker.reset()
    return "Tracker has been reset successfully."

def get_site_summary() -> str:
    """Returns a general site safety summary based on recent events."""
    store = get_event_store()
    if not store:
        return "No data available."
        
    events = store.query_events()
    high_risk_count = sum(1 for e in events if e.get("severity") in ("HIGH", "CRITICAL"))
    total_count = len(events)
    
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
