"""
icsi/events/store.py — SQLite event store with hash-chain integrity.

All public methods are thread-safe (SQLAlchemy handles connection pooling).
All methods return plain dicts — never SQLAlchemy ORM objects — so callers
have no SQLAlchemy dependency.

Hash chain
----------
Each Event row stores:
  content_hash : SHA-256 of the event's immutable content fields.
  prev_hash    : content_hash of the chronologically previous event,
                 or the literal string "GENESIS" for the first event.

verify_chain() re-computes every hash and checks linkage without modifying
the DB. A tampered row causes it to return the first offending event_id.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Union

from sqlalchemy import asc, create_engine, desc, or_, select
from sqlalchemy.orm import Session, sessionmaker

from icsi.events.models import Base, Event, Evidence, SceneFrame, Track, Video

_CHAIN_LOCK = threading.Lock()

logger = logging.getLogger("icsi.events.store")

from icsi.paths import data_path

_DEFAULT_DB_PATH = data_path("icsi_events.db")
_DEFAULT_DB_URL = f"sqlite:///{_DEFAULT_DB_PATH}"


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------

def _compute_content_hash(event_dict: Dict[str, Any]) -> str:
    """
    SHA-256 of the event's immutable content fields.
    Field order is deterministic and must not change between releases.
    """
    raw = (
        str(event_dict.get("id", ""))
        + str(event_dict.get("video_id", ""))
        + str(event_dict.get("event_type", ""))
        + str(event_dict.get("start_t", ""))
        + str(event_dict.get("end_t", ""))
        + str(event_dict.get("track_ids_json", ""))
        + str(event_dict.get("zone", ""))
        + str(event_dict.get("severity", ""))
        + str(event_dict.get("confidence", ""))
        + str(event_dict.get("source", ""))
        + str(event_dict.get("description", ""))
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _row_to_dict(row: Any) -> Dict[str, Any]:
    """
    Convert any SQLAlchemy mapped ORM row to a plain dict.

    Uses sqlalchemy.inspect() to iterate the mapper's column attributes,
    which gives the correct Python attribute names (e.g. 'event_type') even
    when the underlying column name differs (e.g. mapped to DB column 'type').
    """
    from sqlalchemy import inspect as sa_inspect
    mapper = sa_inspect(type(row))
    d = {}
    for attr in mapper.mapper.column_attrs:
        # attr.key = Python attribute name (e.g. 'event_type')
        d[attr.key] = getattr(row, attr.key)
    return d


# ---------------------------------------------------------------------------
# EventStore
# ---------------------------------------------------------------------------

class EventStore:
    """
    Thread-safe SQLite event store for the ICSI platform.

    Usage::

        store = EventStore()                     # production DB
        store = EventStore("sqlite:///:memory:") # in-memory for tests

    All write methods return the persisted record as a plain dict.
    """

    def __init__(self, db_url: Optional[str] = None) -> None:
        url = db_url or _DEFAULT_DB_URL
        # Ensure data/ directory exists for file-based DBs
        if url.startswith("sqlite:///") and ":memory:" not in url:
            db_file = url.replace("sqlite:///", "")
            os.makedirs(os.path.dirname(db_file), exist_ok=True)

        self._engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        Base.metadata.create_all(self._engine, checkfirst=True)
        self._Session = sessionmaker(bind=self._engine, autoflush=True, autocommit=False, expire_on_commit=False)
        logger.info("EventStore initialised: %s", url)

    # ------------------------------------------------------------------
    # Session context manager
    # ------------------------------------------------------------------

    @contextmanager
    def _session(self) -> Generator[Session, None, None]:
        """Yield a managed session; commit on success, rollback on error."""
        session: Session = self._Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ------------------------------------------------------------------
    # Videos
    # ------------------------------------------------------------------

    def create_video(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Register a video source or live-camera session.

        Parameters
        ----------
        data : dict with optional keys:
            filename, duration_s, fps, width, height, camera_id
            id (auto-generated if absent)
        """
        now = time.time()
        row = Video(
            id=data.get("id") or str(uuid.uuid4()),
            filename=data.get("filename"),
            duration_s=data.get("duration_s"),
            fps=data.get("fps"),
            width=data.get("width"),
            height=data.get("height"),
            camera_id=data.get("camera_id"),
            created_at=now,
        )
        with self._session() as s:
            s.add(row)
        return _row_to_dict(row)

    def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Return a video record by ID, or None."""
        with self._session() as s:
            row = s.get(Video, video_id)
            return _row_to_dict(row) if row else None

    def find_latest_video(self, filename: str) -> Optional[Dict[str, Any]]:
        """
        Most recent analysed video whose stored filename is `filename`, or an upload of it
        (uploads are stored as '<uuid>_<filename>').
        """
        literal = filename.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._session() as s:
            stmt = (
                select(Video)
                .where(or_(Video.filename == filename, Video.filename.like(f"%\\_{literal}", escape="\\")))
                .order_by(desc(Video.created_at))
                .limit(1)
            )
            row = s.execute(stmt).scalars().first()
            return _row_to_dict(row) if row else None

    # ------------------------------------------------------------------
    # Tracks
    # ------------------------------------------------------------------

    def upsert_track(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Insert or update a track record.

        data must contain 'track_label'. If a track with the same
        track_label + video_id already exists, last_seen_t is updated.
        """
        now = time.time()
        with self._session() as s:
            stmt = select(Track).where(
                Track.track_label == data.get("track_label"),
                Track.video_id == data.get("video_id"),
            )
            existing = s.execute(stmt).scalars().first()
            if existing:
                existing.last_seen_t = data.get("last_seen_t", now)
                return _row_to_dict(existing)
            row = Track(
                id=data.get("id") or str(uuid.uuid4()),
                video_id=data.get("video_id"),
                track_label=data.get("track_label"),
                first_seen_t=data.get("first_seen_t", now),
                last_seen_t=data.get("last_seen_t", now),
                created_at=now,
            )
            s.add(row)
            return _row_to_dict(row)

    # ------------------------------------------------------------------
    # Scene frames
    # ------------------------------------------------------------------

    def ingest_frame(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """
        Store one per-frame scene-graph snapshot.

        frame must contain:
            timestamp_s  : float — seconds from video start (or epoch for live)
            entities_json: str   — JSON list of entity dicts
            relations_json: str  — JSON list of relation dicts
        Optional:
            video_id, frame_idx
        """
        now = time.time()
        row = SceneFrame(
            id=str(uuid.uuid4()),
            video_id=frame.get("video_id"),
            timestamp_s=frame["timestamp_s"],
            entities_json=frame.get("entities_json", "[]"),
            relations_json=frame.get("relations_json", "[]"),
            frame_idx=frame.get("frame_idx"),
            created_at=now,
        )
        with self._session() as s:
            s.add(row)
        return _row_to_dict(row)

    def get_scene_at(
        self,
        video_id: str,
        timestamp_s: float,
        tolerance_s: float = 0.5,
    ) -> Optional[Dict[str, Any]]:
        """
        Return the scene frame closest to timestamp_s within ±tolerance_s.

        Returns None if no frame exists within the tolerance window.
        """
        with self._session() as s:
            stmt = (
                select(SceneFrame)
                .where(
                    SceneFrame.video_id == video_id,
                    SceneFrame.timestamp_s >= timestamp_s - tolerance_s,
                    SceneFrame.timestamp_s <= timestamp_s + tolerance_s,
                )
                .order_by(asc(SceneFrame.timestamp_s))
                .limit(1)
            )
            row = s.execute(stmt).scalars().first()
            if not row:
                return None
            d = _row_to_dict(row)
            # Deserialise JSON blobs for convenience
            d["entities"] = json.loads(d.pop("entities_json", "[]"))
            d["relations"] = json.loads(d.pop("relations_json", "[]"))
            return d

    def get_scene_frames(self, video_id: str) -> List[Dict[str, Any]]:
        """All scene frames of a video in time order (entities_json left serialized)."""
        with self._session() as s:
            stmt = select(SceneFrame).where(SceneFrame.video_id == video_id).order_by(asc(SceneFrame.timestamp_s))
            return [_row_to_dict(r) for r in s.execute(stmt).scalars().all()]

    # ------------------------------------------------------------------
    # Events (with hash chain)
    # ------------------------------------------------------------------

    def _get_last_event(self, session: Session) -> Optional[Event]:
        """The most recently chained event, or None if the store is empty."""
        stmt = select(Event).order_by(Event.created_at.desc()).limit(1)
        return session.execute(stmt).scalars().first()

    def _get_last_content_hash(self, session: Session) -> str:
        """
        Return the content_hash of the most recently created event,
        or "GENESIS" if no events exist yet.
        """
        last = self._get_last_event(session)
        if last and last.content_hash:
            return last.content_hash
        return "GENESIS"

    def create_event(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a safety event and attach it to the hash chain.

        Required fields in data:
            event_type : str  — e.g. "PPE_VIOLATION", "FALL", "ZONE_INTRUSION"
            start_t    : float
        Optional:
            video_id, end_t, track_ids (list[str]), zone, severity, confidence,
            evidence_clip_path, keyframe_path, source
        """
        now = time.time()
        track_ids = data.get("track_ids", [])

        event_dict: Dict[str, Any] = {
            "id": data.get("id") or str(uuid.uuid4()),
            "video_id": data.get("video_id"),
            "event_type": data["event_type"],
            "start_t": float(data["start_t"]),
            "end_t": float(data["end_t"]) if data.get("end_t") is not None else None,
            "track_ids_json": json.dumps(track_ids),
            "zone": data.get("zone"),
            "severity": data.get("severity", "MEDIUM"),
            "confidence": data.get("confidence"),
            "evidence_clip_path": data.get("evidence_clip_path"),
            "keyframe_path": data.get("keyframe_path"),
            "source": data.get("source"),
            "description": data.get("description"),
        }

        content_hash = _compute_content_hash(event_dict)
        event_dict["content_hash"] = content_hash

        # The chain is ordered by created_at. Under one lock, link to the previous event and
        # make created_at strictly increasing: several events raised in the same frame can
        # share a time.time() value (coarse clock on Windows), and concurrent writers must
        # not both link to the same parent.
        with _CHAIN_LOCK, self._session() as s:
            last = self._get_last_event(s)
            event_dict["prev_hash"] = last.content_hash if last and last.content_hash else "GENESIS"
            if last is not None and last.created_at is not None and now <= last.created_at:
                now = last.created_at + 1e-6
            event_dict["created_at"] = now
            row = Event(
                id=event_dict["id"],
                video_id=event_dict["video_id"],
                event_type=event_dict["event_type"],
                start_t=event_dict["start_t"],
                end_t=event_dict["end_t"],
                track_ids_json=event_dict["track_ids_json"],
                zone=event_dict["zone"],
                severity=event_dict["severity"],
                confidence=event_dict["confidence"],
                evidence_clip_path=event_dict["evidence_clip_path"],
                keyframe_path=event_dict["keyframe_path"],
                source=event_dict["source"],
                description=event_dict["description"],
                content_hash=content_hash,
                prev_hash=event_dict["prev_hash"],
                created_at=now,
            )
            s.add(row)

        result = {**event_dict}
        result["track_ids"] = track_ids
        return result

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Return a single event by ID, or None."""
        with self._session() as s:
            row = s.get(Event, event_id)
            if not row:
                return None
            d = _row_to_dict(row)
            d["track_ids"] = json.loads(d.pop("track_ids_json", "[]"))
            return d

    def count_events_by_severity(self) -> Dict[str, int]:
        """Return {severity: count} over all stored events, computed in SQL."""
        from sqlalchemy import func
        with self._session() as s:
            rows = s.execute(select(Event.severity, func.count()).group_by(Event.severity)).all()
            return {str(sev or "UNKNOWN"): int(n) for sev, n in rows}

    def query_events(
        self,
        event_type: Optional[str] = None,
        zone: Optional[str] = None,
        track_id: Optional[str] = None,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
        video_id: Optional[str] = None,
        severity: Optional[Union[str, List[str]]] = None,
        limit: Optional[int] = 200,
    ) -> List[Dict[str, Any]]:
        """
        Query events with optional filters, most recently recorded first.

        All filters are ANDed and applied in SQL before ``limit``.
        track_id filter checks if the track is in the JSON track_ids list.
        ``limit=None`` returns every matching event.

        Results are ordered by ``created_at`` (record time). ``start_t`` is not a
        usable global ordering: video-upload events use seconds from the start of
        the clip while live events use Unix epoch seconds.
        """
        with self._session() as s:
            stmt = select(Event)
            if event_type:
                stmt = stmt.where(Event.event_type == event_type)
            if zone:
                stmt = stmt.where(Event.zone == zone)
            if t_start is not None:
                stmt = stmt.where(Event.start_t >= t_start)
            if t_end is not None:
                stmt = stmt.where(Event.start_t <= t_end)
            if video_id:
                stmt = stmt.where(Event.video_id == video_id)
            if severity:
                if isinstance(severity, (list, tuple, set)):
                    stmt = stmt.where(Event.severity.in_(list(severity)))
                else:
                    stmt = stmt.where(Event.severity == severity)
            if track_id:
                # Coarse SQL prefilter on the JSON text; exact membership is re-checked below.
                stmt = stmt.where(Event.track_ids_json.contains(json.dumps(track_id)))
            stmt = stmt.order_by(Event.created_at.desc(), Event.start_t.desc())
            if limit is not None:
                stmt = stmt.limit(limit)

            rows = s.execute(stmt).scalars().all()
            results = []
            for row in rows:
                d = _row_to_dict(row)
                ids = json.loads(d.pop("track_ids_json", "[]"))
                # Apply track_id filter post-query (JSON field)
                if track_id and track_id not in ids:
                    continue
                d["track_ids"] = ids
                results.append(d)
            return results

    # ------------------------------------------------------------------
    # Hash chain verification
    # ------------------------------------------------------------------

    def verify_chain(self) -> Dict[str, Any]:
        """
        Verify the integrity of the entire event hash chain.

        Returns
        -------
        {
            "ok": bool,
            "checked": int,          # number of events checked
            "first_tampered_id": str | None,  # first bad event ID, or None
            "message": str
        }
        """
        with self._session() as s:
            stmt = select(Event).order_by(asc(Event.created_at))
            rows = s.execute(stmt).scalars().all()

        if not rows:
            return {"ok": True, "checked": 0, "first_tampered_id": None,
                    "message": "No events in store."}

        expected_prev = "GENESIS"
        for i, row in enumerate(rows):
            event_dict: Dict[str, Any] = {
                "id": row.id,
                "video_id": row.video_id,
                "event_type": row.event_type,
                "start_t": row.start_t,
                "end_t": row.end_t,
                "track_ids_json": row.track_ids_json,
                "zone": row.zone,
                "severity": row.severity,
                "confidence": row.confidence,
                "source": row.source,
                "description": row.description,
            }
            recomputed_hash = _compute_content_hash(event_dict)

            # Check stored hash matches content
            if row.content_hash != recomputed_hash:
                logger.warning("Hash mismatch at event %s (index %d)", row.id, i)
                return {
                    "ok": False,
                    "checked": i + 1,
                    "first_tampered_id": row.id,
                    "message": f"Content hash mismatch at event index {i} (id={row.id}).",
                }

            # Check prev_hash linkage
            if row.prev_hash != expected_prev:
                logger.warning("Chain break at event %s (index %d)", row.id, i)
                return {
                    "ok": False,
                    "checked": i + 1,
                    "first_tampered_id": row.id,
                    "message": f"Chain linkage broken at event index {i} (id={row.id}).",
                }

            expected_prev = row.content_hash

        return {
            "ok": True,
            "checked": len(rows),
            "first_tampered_id": None,
            "message": f"Chain verified: {len(rows)} events intact.",
        }

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    def create_evidence(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Store an evidence record (clip + keyframe paths) for an event."""
        now = time.time()
        row = Evidence(
            id=data.get("id") or str(uuid.uuid4()),
            event_id=data["event_id"],
            clip_path=data.get("clip_path"),
            keyframe_path=data.get("keyframe_path"),
            clip_start_t=data.get("clip_start_t"),
            clip_end_t=data.get("clip_end_t"),
            created_at=now,
        )
        with self._session() as s:
            s.add(row)
        return _row_to_dict(row)

    def get_evidence_for_event(self, event_id: str) -> List[Dict[str, Any]]:
        """Return all evidence records for an event."""
        with self._session() as s:
            stmt = select(Evidence).where(Evidence.event_id == event_id)
            rows = s.execute(stmt).scalars().all()
            return [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tamper helper (for testing only — never exposed via API)
    # ------------------------------------------------------------------

    def _tamper_event_for_testing(self, event_id: str, new_severity: str) -> None:
        """
        Directly mutate an event field WITHOUT updating the hash.
        Used only in tests to verify that verify_chain() detects tampering.
        """
        with self._session() as s:
            row = s.get(Event, event_id)
            if row:
                row.severity = new_severity


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_store_instance: Optional[EventStore] = None


def get_event_store() -> EventStore:
    """Return the module-level singleton EventStore (production DB)."""
    global _store_instance
    if _store_instance is None:
        _store_instance = EventStore()
    return _store_instance
