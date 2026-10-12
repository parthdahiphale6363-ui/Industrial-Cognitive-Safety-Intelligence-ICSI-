"""
icsi/investigation/store.py — SQLite store for background jobs.
"""
import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from icsi.events.models import Base
from icsi.investigation.models import Job

logger = logging.getLogger("icsi.investigation.store")

class JobStore:
    def __init__(self, db_url: str = None):
        if db_url is None:
            import os
            db_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data", "icsi_events.db"
            )
            db_url = f"sqlite:///{db_path}"
        self._engine = create_engine(db_url, connect_args={"check_same_thread": False}, echo=False)
        Base.metadata.create_all(self._engine, checkfirst=True)
        self._Session = sessionmaker(bind=self._engine, autoflush=True, autocommit=False, expire_on_commit=False)

    def _row_to_dict(self, row: Job) -> Dict[str, Any]:
        return {
            "id": row.id,
            "video_path": row.video_path,
            "status": row.status,
            "progress": row.progress,
            "result_json": row.result_json,
            "error": row.error,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }

    def create_job(self, video_path: str) -> Dict[str, Any]:
        now = time.time()
        job = Job(
            id=str(uuid.uuid4()),
            video_path=video_path,
            status="PENDING",
            progress=0.0,
            created_at=now,
            updated_at=now
        )
        with self._Session() as s:
            s.add(job)
            s.commit()
            return self._row_to_dict(job)

    def update_job(self, job_id: str, status: str = None, progress: float = None, result: dict = None, error: str = None) -> Optional[Dict[str, Any]]:
        with self._Session() as s:
            job = s.get(Job, job_id)
            if not job:
                return None
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = progress
            if result is not None:
                job.result_json = json.dumps(result)
            if error is not None:
                job.error = error
            job.updated_at = time.time()
            s.commit()
            return self._row_to_dict(job)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._Session() as s:
            job = s.get(Job, job_id)
            if not job:
                return None
            return self._row_to_dict(job)

_job_store_instance: Optional[JobStore] = None

def get_job_store() -> JobStore:
    global _job_store_instance
    if _job_store_instance is None:
        _job_store_instance = JobStore()
    return _job_store_instance
