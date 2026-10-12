"""
icsi/events/schema.py — Pydantic request/response models for the events API.

All schemas use pydantic v2 style.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class VideoCreate(BaseModel):
    filename: Optional[str] = None
    duration_s: Optional[float] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    camera_id: Optional[str] = None


class FrameIngest(BaseModel):
    """
    Schema for POST /api/events/ingest-frame.

    tracked_workers : list of dicts from ByteTracker.update().
    timestamp_s     : seconds from video start (or epoch for live sessions).
    video_id        : DB ID of the parent Video row (None for ad-hoc live ingest).
    frame_idx       : frame index within the video.
    zone            : zone label for violation auto-detection.
    auto_create_events: if True, PPE violations found in workers are auto-stored.
    """
    tracked_workers: List[Dict[str, Any]] = Field(default_factory=list)
    timestamp_s: float
    video_id: Optional[str] = None
    frame_idx: Optional[int] = None
    zone: str = "Live Camera"
    auto_create_events: bool = False


class EventCreate(BaseModel):
    event_type: str
    start_t: float
    end_t: Optional[float] = None
    track_ids: List[str] = Field(default_factory=list)
    zone: Optional[str] = "Live Camera"
    severity: Optional[str] = "MEDIUM"
    confidence: Optional[float] = None
    evidence_clip_path: Optional[str] = None
    keyframe_path: Optional[str] = None
    source: Optional[str] = None
    video_id: Optional[str] = None


class EventQuery(BaseModel):
    event_type: Optional[str] = None
    zone: Optional[str] = None
    track_id: Optional[str] = None
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    video_id: Optional[str] = None
    severity: Optional[str] = None
    limit: int = 100


class EvidenceExportRequest(BaseModel):
    video_path: str
    window_s: float = 5.0
    export_clip: bool = True
    export_keyframe: bool = True


class TtcRequest(BaseModel):
    pos_a: List[float] = Field(..., min_length=2, max_length=2)
    vel_a: List[float] = Field(..., min_length=2, max_length=2)
    pos_b: List[float] = Field(..., min_length=2, max_length=2)
    vel_b: List[float] = Field(..., min_length=2, max_length=2)


class PetRequest(BaseModel):
    zone_exit_t_a: float
    zone_entry_t_b: float


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class StatusResponse(BaseModel):
    status: str
    message: str


class ChainVerifyResponse(BaseModel):
    ok: bool
    checked: int
    first_tampered_id: Optional[str]
    message: str
