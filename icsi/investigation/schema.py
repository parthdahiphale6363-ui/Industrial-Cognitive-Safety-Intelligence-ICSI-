"""
icsi/investigation/schema.py — Pydantic models for investigation API.
"""
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

class JobStartRequest(BaseModel):
    video_path: str

class JobStatusResponse(BaseModel):
    id: str
    status: str
    progress: float
    video_path: str
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None

class ReportResponse(BaseModel):
    job_id: str
    report: Dict[str, Any]
