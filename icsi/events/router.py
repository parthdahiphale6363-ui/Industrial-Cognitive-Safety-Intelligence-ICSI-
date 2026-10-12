"""
icsi/events/router.py — FastAPI APIRouter for the Phase 1 event store.

All endpoints check feature_flags.json["phase1_events"]["enabled"].
If the flag is False, they return HTTP 503 with a DISABLED message.
This ensures the existing pipeline is completely unaffected when the
flag is off.

Mount point (set in api_gateway.py):
    app.include_router(events_router, prefix="/api")

Endpoints registered:
    POST   /api/events/video                 register a video source
    POST   /api/events/ingest-frame          store one frame's scene graph
    POST   /api/events/event                 create a safety event
    GET    /api/events/events                query events (filter params)
    GET    /api/events/events/{event_id}     get single event
    GET    /api/events/scene                 scene state at timestamp t
    POST   /api/events/ttc                   TTC between two entities
    POST   /api/events/pet                   PET between two entities in zone
    POST   /api/events/evidence/{event_id}   export clip + keyframe for event
    GET    /api/events/chain/verify          verify hash chain integrity
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from icsi.events.evidence import export_clip, export_keyframe
from icsi.events.query import compute_pet, compute_ttc
from icsi.events.scene_export import build_scene_frame, detect_violations_from_workers
from icsi.events.schema import (
    ChainVerifyResponse,
    EvidenceExportRequest,
    EventCreate,
    FrameIngest,
    PetRequest,
    StatusResponse,
    TtcRequest,
    VideoCreate,
)
from icsi.events.store import get_event_store

logger = logging.getLogger("icsi.events.router")

events_router = APIRouter(tags=["events"])

# ---------------------------------------------------------------------------
# Feature-flag guard
# ---------------------------------------------------------------------------

_FLAGS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "feature_flags.json",
)


def _check_enabled() -> None:
    """Raise HTTP 503 if phase1_events is disabled in feature_flags.json."""
    try:
        with open(_FLAGS_PATH, "r", encoding="utf-8") as f:
            flags = json.load(f)
        if not flags.get("phase1_events", {}).get("enabled", False):
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "DISABLED",
                    "message": (
                        "Phase 1 event store is disabled. "
                        'Set feature_flags.json["phase1_events"]["enabled"] = true to enable it.'
                    ),
                },
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Could not read feature_flags.json: %s", exc)
        raise HTTPException(status_code=500, detail=f"Feature flag read error: {exc}")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@events_router.post("/events/video", summary="Register a video source")
async def register_video(body: VideoCreate) -> Dict[str, Any]:
    """Register a video or live-session source. Returns the created Video record."""
    _check_enabled()
    store = get_event_store()
    record = store.create_video(body.model_dump())
    return {"status": "CREATED", "video": record}


@events_router.post("/events/ingest-frame", summary="Store a per-frame scene graph")
async def ingest_frame(body: FrameIngest) -> Dict[str, Any]:
    """
    Convert tracked worker output into a scene-frame snapshot and store it.
    Optionally auto-create PPE violation events for compliant=False workers.
    """
    _check_enabled()
    store = get_event_store()

    scene = build_scene_frame(
        tracked_workers=body.tracked_workers,
        timestamp_s=body.timestamp_s,
        video_id=body.video_id,
        frame_idx=body.frame_idx,
    )
    frame_record = store.ingest_frame(scene)

    auto_events: List[Dict[str, Any]] = []
    if body.auto_create_events:
        violation_specs = detect_violations_from_workers(
            body.tracked_workers,
            timestamp_s=body.timestamp_s,
            video_id=body.video_id,
            zone=body.zone,
        )
        for spec in violation_specs:
            ev = store.create_event(spec)
            auto_events.append(ev)

    return {
        "status": "INGESTED",
        "frame_id": frame_record["id"],
        "entities_count": len(body.tracked_workers),
        "auto_events_created": len(auto_events),
        "auto_events": auto_events,
    }


@events_router.post("/events/event", summary="Create a safety event")
async def create_event(body: EventCreate) -> Dict[str, Any]:
    """
    Create a safety event and append it to the hash chain.
    Returns the full event record including content_hash and prev_hash.
    """
    _check_enabled()
    store = get_event_store()
    record = store.create_event(body.model_dump())
    return {"status": "CREATED", "event": record}


@events_router.get("/events/events", summary="Query events")
async def query_events(
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    zone: Optional[str] = Query(None, description="Filter by zone"),
    track_id: Optional[str] = Query(None, description="Filter by track ID"),
    t_start: Optional[float] = Query(None, description="Start timestamp (seconds)"),
    t_end: Optional[float] = Query(None, description="End timestamp (seconds)"),
    video_id: Optional[str] = Query(None, description="Filter by video ID"),
    severity: Optional[str] = Query(None, description="Filter by severity"),
    limit: int = Query(100, ge=1, le=1000),
) -> Dict[str, Any]:
    """Query stored events with optional filters. All filters are ANDed."""
    _check_enabled()
    store = get_event_store()
    results = store.query_events(
        event_type=event_type,
        zone=zone,
        track_id=track_id,
        t_start=t_start,
        t_end=t_end,
        video_id=video_id,
        severity=severity,
        limit=limit,
    )
    return {"status": "OK", "count": len(results), "events": results}


@events_router.get("/events/events/{event_id}", summary="Get a single event")
async def get_event(event_id: str) -> Dict[str, Any]:
    """Return a single event by ID."""
    _check_enabled()
    store = get_event_store()
    record = store.get_event(event_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    return {"status": "OK", "event": record}


@events_router.get("/events/scene", summary="Get scene state at timestamp")
async def get_scene_at(
    video_id: str = Query(..., description="Video/session ID"),
    timestamp_s: float = Query(..., description="Timestamp in seconds"),
    tolerance_s: float = Query(0.5, description="Search tolerance in seconds"),
) -> Dict[str, Any]:
    """Return the scene-graph snapshot closest to the requested timestamp."""
    _check_enabled()
    store = get_event_store()
    frame = store.get_scene_at(video_id, timestamp_s, tolerance_s)
    if not frame:
        raise HTTPException(
            status_code=404,
            detail=f"No scene frame found for video '{video_id}' near t={timestamp_s}s.",
        )
    return {"status": "OK", "scene_frame": frame}


@events_router.post("/events/ttc", summary="Compute Time-To-Collision")
async def compute_ttc_endpoint(body: TtcRequest) -> Dict[str, Any]:
    """
    Compute Time-To-Collision (TTC) between two moving entities.
    Positions and velocities are in pixels / pixels-per-frame (uncalibrated).
    """
    _check_enabled()
    result = compute_ttc(
        pos_a=tuple(body.pos_a),   # type: ignore[arg-type]
        vel_a=tuple(body.vel_a),   # type: ignore[arg-type]
        pos_b=tuple(body.pos_b),   # type: ignore[arg-type]
        vel_b=tuple(body.vel_b),   # type: ignore[arg-type]
    )
    return {"status": "OK", "ttc": result}


@events_router.post("/events/pet", summary="Compute Post-Encroachment Time")
async def compute_pet_endpoint(body: PetRequest) -> Dict[str, Any]:
    """
    Compute Post-Encroachment Time (PET) from zone exit/entry timestamps.
    A negative PET means the entities overlapped (conflict event).
    """
    _check_enabled()
    result = compute_pet(body.zone_exit_t_a, body.zone_entry_t_b)
    return {"status": "OK", "pet": result}


@events_router.post("/events/evidence/{event_id}", summary="Export evidence for an event")
async def export_evidence(event_id: str, body: EvidenceExportRequest) -> Dict[str, Any]:
    """
    Export a clip and/or keyframe for the specified event from a video file.
    Stores the paths in the Evidence table and returns them.
    """
    _check_enabled()
    store = get_event_store()
    event = store.get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")

    results: Dict[str, Any] = {"event_id": event_id, "clip_path": None, "keyframe_path": None}

    if body.export_clip:
        clip = export_clip(
            video_path=body.video_path,
            event_start_t=event["start_t"],
            event_end_t=event.get("end_t"),
            window_s=body.window_s,
            event_id=event_id,
        )
        results["clip_path"] = clip

    if body.export_keyframe:
        kf = export_keyframe(
            video_path=body.video_path,
            event_start_t=event["start_t"],
            event_id=event_id,
        )
        results["keyframe_path"] = kf

    if results["clip_path"] or results["keyframe_path"]:
        ev_record = store.create_evidence({
            "event_id": event_id,
            "clip_path": results["clip_path"],
            "keyframe_path": results["keyframe_path"],
            "clip_start_t": event["start_t"] - body.window_s,
            "clip_end_t": (event.get("end_t") or event["start_t"]) + body.window_s,
        })
        results["evidence_id"] = ev_record["id"]

    return {"status": "OK", **results}


@events_router.get(
    "/events/chain/verify",
    response_model=ChainVerifyResponse,
    summary="Verify hash chain integrity",
)
async def verify_chain() -> ChainVerifyResponse:
    """
    Verify the SHA-256 hash chain across all stored events.
    Returns ok=True if all hashes are intact; otherwise returns the first
    tampered event ID.
    """
    _check_enabled()
    store = get_event_store()
    result = store.verify_chain()
    return ChainVerifyResponse(**result)
