"""
icsi/events/models.py — SQLAlchemy ORM table definitions for the ICSI event store.

Tables
------
videos      : source video metadata
tracks      : persistent worker/object tracks
scene_frames: per-frame scene-graph snapshots (entities + relations)
events      : safety events with hash-chain integrity columns
evidence    : exported clips and keyframes per event
rule_hits   : future Phase 4 rule-engine hit log (placeholder)
"""
from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship

logger = logging.getLogger("icsi.events.models")


class Base(DeclarativeBase):
    """Shared declarative base for all ICSI event tables."""
    pass


# ---------------------------------------------------------------------------
# videos
# ---------------------------------------------------------------------------

class Video(Base):
    """
    Source video (or live-session) metadata.

    For live detection, a synthetic Video row is created per session with
    filename='LIVE' and duration_s=None.
    """
    __tablename__ = "videos"

    id: str = Column(String, primary_key=True)
    filename: Optional[str] = Column(String, nullable=True)
    duration_s: Optional[float] = Column(Float, nullable=True)
    fps: Optional[float] = Column(Float, nullable=True)
    width: Optional[int] = Column(Integer, nullable=True)
    height: Optional[int] = Column(Integer, nullable=True)
    camera_id: Optional[str] = Column(String, nullable=True)
    created_at: float = Column(Float, nullable=False)

    scene_frames = relationship("SceneFrame", back_populates="video", cascade="all, delete-orphan")
    events = relationship("Event", back_populates="video", cascade="all, delete-orphan")
    tracks = relationship("Track", back_populates="video", cascade="all, delete-orphan")


# ---------------------------------------------------------------------------
# tracks
# ---------------------------------------------------------------------------

class Track(Base):
    """
    Persistent track record for one worker/object across a video or live session.
    track_label corresponds to the ByteTracker worker_id (e.g. 'W-001').
    """
    __tablename__ = "tracks"

    id: str = Column(String, primary_key=True)
    video_id: Optional[str] = Column(String, ForeignKey("videos.id"), nullable=True)
    track_label: Optional[str] = Column(String, nullable=True, index=True)
    first_seen_t: Optional[float] = Column(Float, nullable=True)
    last_seen_t: Optional[float] = Column(Float, nullable=True)
    created_at: float = Column(Float, nullable=False)

    video = relationship("Video", back_populates="tracks")


# ---------------------------------------------------------------------------
# scene_frames
# ---------------------------------------------------------------------------

class SceneFrame(Base):
    """
    Per-frame scene-graph snapshot.

    entities_json : JSON list of entity dicts (id, class, bbox, position_m, velocity_mps)
    relations_json: JSON list of relation dicts (entity_a, entity_b, distance_px, distance_m)

    position_m and distance_m are None (labelled "uncalibrated") unless a
    homography matrix is configured in feature_flags.json.
    """
    __tablename__ = "scene_frames"

    id: str = Column(String, primary_key=True)
    video_id: Optional[str] = Column(String, ForeignKey("videos.id"), nullable=True)
    timestamp_s: float = Column(Float, nullable=False, index=True)
    entities_json: str = Column(Text, nullable=False)
    relations_json: str = Column(Text, nullable=False)
    frame_idx: Optional[int] = Column(Integer, nullable=True)
    created_at: float = Column(Float, nullable=False)

    video = relationship("Video", back_populates="scene_frames")


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

class Event(Base):
    """
    Safety event with hash-chain integrity.

    Hash chain columns
    ------------------
    content_hash : SHA-256 of the event's immutable content fields.
    prev_hash    : content_hash of the chronologically previous event
                   (or the literal string "GENESIS" for the first event).

    Tamper detection: verify_chain() in store.py re-computes all hashes and
    checks that each record's stored hash matches the recomputed hash AND that
    prev_hash matches the previous record's content_hash.
    """
    __tablename__ = "events"

    id: str = Column(String, primary_key=True)
    video_id: Optional[str] = Column(String, ForeignKey("videos.id"), nullable=True)
    event_type: str = Column("type", String, nullable=False, index=True)
    start_t: float = Column(Float, nullable=False, index=True)
    end_t: Optional[float] = Column(Float, nullable=True)
    track_ids_json: Optional[str] = Column(Text, nullable=True)     # JSON list of str
    zone: Optional[str] = Column(String, nullable=True, index=True)
    severity: Optional[str] = Column(String, nullable=True)         # LOW/MEDIUM/HIGH/CRITICAL
    confidence: Optional[float] = Column(Float, nullable=True)
    evidence_clip_path: Optional[str] = Column(String, nullable=True)
    keyframe_path: Optional[str] = Column(String, nullable=True)
    source: Optional[str] = Column(String, nullable=True)           # yolo/hsv_fallback/…
    description: Optional[str] = Column(Text, nullable=True)
    content_hash: Optional[str] = Column(String, nullable=True)
    prev_hash: Optional[str] = Column(String, nullable=True)
    created_at: float = Column(Float, nullable=False)

    video = relationship("Video", back_populates="events")
    evidence_records = relationship("Evidence", back_populates="event", cascade="all, delete-orphan")
    rule_hits = relationship("RuleHit", back_populates="event", cascade="all, delete-orphan")


# ---------------------------------------------------------------------------
# evidence
# ---------------------------------------------------------------------------

class Evidence(Base):
    """
    Exported evidence clip and/or annotated keyframe for a safety event.

    clip_start_t / clip_end_t define the ±window around the event
    (default ±5 s, configurable in feature_flags.json).
    """
    __tablename__ = "evidence"

    id: str = Column(String, primary_key=True)
    event_id: str = Column(String, ForeignKey("events.id"), nullable=False, index=True)
    clip_path: Optional[str] = Column(String, nullable=True)
    keyframe_path: Optional[str] = Column(String, nullable=True)
    clip_start_t: Optional[float] = Column(Float, nullable=True)
    clip_end_t: Optional[float] = Column(Float, nullable=True)
    created_at: float = Column(Float, nullable=False)

    event = relationship("Event", back_populates="evidence_records")


# ---------------------------------------------------------------------------
# rule_hits  (placeholder for Phase 4)
# ---------------------------------------------------------------------------

class RuleHit(Base):
    """
    Record of a safety rule firing against a stored event.
    Populated by Phase 4 rule engine; empty in Phase 1.
    """
    __tablename__ = "rule_hits"

    id: str = Column(String, primary_key=True)
    rule_id: str = Column(String, nullable=False, index=True)
    event_id: str = Column(String, ForeignKey("events.id"), nullable=False, index=True)
    hit_at_t: float = Column(Float, nullable=False)
    created_at: float = Column(Float, nullable=False)

    event = relationship("Event", back_populates="rule_hits")
