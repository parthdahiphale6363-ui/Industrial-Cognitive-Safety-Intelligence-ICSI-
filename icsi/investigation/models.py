"""
icsi/investigation/models.py — SQLAlchemy ORM for background jobs.
"""
from sqlalchemy import Column, Float, Integer, String, Text
from icsi.events.models import Base

class Job(Base):
    """
    Background investigation job for whole-video processing.
    """
    __tablename__ = "jobs"

    id: str = Column(String, primary_key=True)
    video_path: str = Column(String, nullable=False)
    status: str = Column(String, nullable=False, default="PENDING")  # PENDING, RUNNING, COMPLETED, FAILED
    progress: float = Column(Float, nullable=False, default=0.0)
    result_json: str = Column(Text, nullable=True)
    error: str = Column(Text, nullable=True)
    created_at: float = Column(Float, nullable=False)
    updated_at: float = Column(Float, nullable=False)
