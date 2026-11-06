"""
icsi/narration_routes.py — API routes for Narration, Feedback, and Admin Review.

Endpoints:
- GET  /api/incidents/{id}/narration
- POST /api/incidents/{id}/feedback
- GET  /api/incidents/review
Auth:
- X-Admin-Token header matching ADMIN_TOKEN env var.
- 401 if token is invalid.
- 403 if ADMIN_TOKEN is not set on the server.
"""
import logging
import os
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("icsi.narration_routes")

router = APIRouter(tags=["narration-ai"])

# In-memory recent incident cache for narration lookup
_RECENT_INCIDENTS: Dict[str, Dict[str, Any]] = {}
_MAX_RECENT = 500


def cache_incident(incident_id: str, incident_data: Dict[str, Any]) -> None:
    """Store an incident in the ephemeral lookup cache."""
    if not incident_id:
        return
    if len(_RECENT_INCIDENTS) > _MAX_RECENT:
        # Prune oldest 100 entries
        keys = list(_RECENT_INCIDENTS.keys())[:100]
        for k in keys:
            _RECENT_INCIDENTS.pop(k, None)
    _RECENT_INCIDENTS[incident_id] = incident_data


def get_cached_incident(incident_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve an incident from cache."""
    return _RECENT_INCIDENTS.get(incident_id)


def verify_admin(x_admin_token: Optional[str] = Header(None)) -> bool:
    """Verify X-Admin-Token against ADMIN_TOKEN environment variable."""
    expected = os.environ.get("ADMIN_TOKEN")
    if not expected:
        raise HTTPException(status_code=403, detail="ADMIN_TOKEN not configured on server")
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(status_code=401, detail="Invalid admin token")
    return True


class FeedbackPayload(BaseModel):
    label: str  # "confirmed" or "false_alarm"
    zone: Optional[str] = ""
    camera: Optional[str] = ""


@router.get("/api/incidents/{incident_id}/narration")
def get_incident_narration(incident_id: str):
    """
    Generate and return template-based narration for a specific incident.
    Does not require admin token so frontend can display annotations if enabled.
    """
    from icsi.narration_engine import build_narration

    inc = get_cached_incident(incident_id)
    if not inc:
        # Fallback: check violation_store
        try:
            from icsi.violation_store import violation_store
            v = violation_store.get_by_id(incident_id)
            if v:
                inc = {
                    "incident_id": incident_id,
                    "worker_id": v.get("subject", "Worker"),
                    "type": "PPE_VIOLATION",
                    "zone": v.get("cam_zone", "Unknown"),
                    "timestamp": v.get("timestamp"),
                    "missing_ppe": v.get("violations", []),
                    "severity_level": 1,
                    "confidence": float(str(v.get("confidence", "0.8")).replace("%", "")) / 100.0 if "%" in str(v.get("confidence", "")) else float(v.get("confidence", 0.8)),
                }
        except Exception as e:
            logger.warning(f"Fallback incident lookup failed: {e}")

    if not inc:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")

    narration = build_narration(inc)
    return {"incident_id": incident_id, **narration}


@router.post("/api/incidents/{incident_id}/feedback")
def submit_incident_feedback(
    incident_id: str,
    payload: FeedbackPayload,
    x_admin_token: Optional[str] = Header(None),
):
    """
    Submit human confirmation or false-alarm feedback for an incident.
    Requires X-Admin-Token.
    """
    verify_admin(x_admin_token)

    from icsi.feedback_store import FeedbackStore
    store = FeedbackStore()
    result = store.add_feedback(
        incident_id=incident_id,
        label=payload.label,
        zone=payload.zone or "",
        camera=payload.camera or "",
    )
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to save feedback"))
    return {"status": "SUCCESS", "incident_id": incident_id, "label": payload.label, "id": result.get("id")}


@router.get("/api/incidents/review")
def get_incidents_review(
    limit: int = 50,
    x_admin_token: Optional[str] = Header(None),
):
    """
    List incidents routed to 'Needs review'.
    Requires X-Admin-Token.
    """
    verify_admin(x_admin_token)

    from icsi.feedback_store import FeedbackStore
    store = FeedbackStore()
    items = store.get_needs_review(limit=limit)
    return {"status": "SUCCESS", "count": len(items), "items": items}


@router.get("/api/ai-layer/metrics")
def get_ai_metrics(x_admin_token: Optional[str] = Header(None)):
    """
    Get AI verification metrics.
    Requires X-Admin-Token.
    """
    verify_admin(x_admin_token)
    from icsi.ai_layer.metrics import compute_metrics
    return compute_metrics()

