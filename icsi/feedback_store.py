"""
icsi/feedback_store.py — Lightweight SQLite store for incident feedback labels.

Stores (incident_id, label, timestamp, zone) in data/feedback.db.
Does NOT alter the existing violations or incident schemas.
Thread-safe via sqlite3.
"""
from contextlib import contextmanager
import logging
import os
import sqlite3
import time
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger("icsi.feedback_store")

_DEFAULT_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_DEFAULT_DB_PATH = os.path.join(_DEFAULT_DB_DIR, "feedback.db")

VALID_LABELS = {"confirmed", "false_alarm"}


class FeedbackStore:
    """
    SQLite-backed store for admin feedback on safety incidents.
    Each record maps an incident_id to a human label (confirmed or false_alarm),
    along with the timestamp and optional zone/camera metadata.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or _DEFAULT_DB_PATH
        self._ensure_dir()
        self._init_db()

    def _ensure_dir(self) -> None:
        """Create the data directory if it doesn't exist."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager that ensures the SQLite connection is always closed."""
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initialize the feedback table if not present."""
        try:
            with self._connection() as conn:
                with conn:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS feedback (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            incident_id TEXT NOT NULL,
                            label TEXT NOT NULL CHECK(label IN ('confirmed', 'false_alarm')),
                            timestamp REAL NOT NULL,
                            zone TEXT DEFAULT '',
                            camera TEXT DEFAULT '',
                            created_at REAL NOT NULL
                        )
                    """)
                    conn.execute("""
                        CREATE INDEX IF NOT EXISTS idx_feedback_incident
                        ON feedback(incident_id)
                    """)
                    conn.execute("""
                        CREATE INDEX IF NOT EXISTS idx_feedback_label
                        ON feedback(label)
                    """)
            logger.info(f"FeedbackStore initialized: {self.db_path}")
        except Exception as e:
            logger.error(f"FeedbackStore init failed: {e}")

    def add_feedback(
        self,
        incident_id: str,
        label: str,
        timestamp: Optional[float] = None,
        zone: str = "",
        camera: str = "",
    ) -> Dict[str, Any]:
        """
        Record a feedback label for an incident.
        """
        if label not in VALID_LABELS:
            return {"ok": False, "error": f"Invalid label: {label}. Must be one of {VALID_LABELS}"}

        if not incident_id or not isinstance(incident_id, str):
            return {"ok": False, "error": "incident_id is required"}

        ts = timestamp if timestamp is not None else time.time()
        now = time.time()

        try:
            with self._connection() as conn:
                with conn:
                    cursor = conn.execute(
                        "INSERT INTO feedback (incident_id, label, timestamp, zone, camera, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (incident_id, label, ts, zone, camera, now),
                    )
                    last_id = cursor.lastrowid
                return {"ok": True, "id": last_id}
        except Exception as e:
            logger.error(f"Failed to add feedback: {e}")
            return {"ok": False, "error": str(e)}

    def get_feedback(self, incident_id: str) -> List[Dict[str, Any]]:
        """Get all feedback records for an incident_id."""
        try:
            with self._connection() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM feedback WHERE incident_id = ? ORDER BY created_at DESC",
                    (incident_id,),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to get feedback: {e}")
            return []

    def get_all_feedback(self, label: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all feedback records, optionally filtered by label."""
        try:
            with self._connection() as conn:
                conn.row_factory = sqlite3.Row
                if label and label in VALID_LABELS:
                    rows = conn.execute(
                        "SELECT * FROM feedback WHERE label = ? ORDER BY created_at DESC LIMIT ?",
                        (label, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to get all feedback: {e}")
            return []

    def get_stats(self) -> Dict[str, int]:
        """Get count of confirmed vs false_alarm labels."""
        try:
            with self._connection() as conn:
                confirmed = conn.execute(
                    "SELECT COUNT(*) FROM feedback WHERE label = 'confirmed'"
                ).fetchone()[0]
                false_alarm = conn.execute(
                    "SELECT COUNT(*) FROM feedback WHERE label = 'false_alarm'"
                ).fetchone()[0]
                total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
                return {"confirmed": confirmed, "false_alarm": false_alarm, "total": total}
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"confirmed": 0, "false_alarm": 0, "total": 0}

    def get_needs_review(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get incidents that need review.
        """
        return self.get_all_feedback(label="false_alarm", limit=limit)
