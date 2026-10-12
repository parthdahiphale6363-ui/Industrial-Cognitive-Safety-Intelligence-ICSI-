"""
icsi/investigation/router.py — FastAPI APIRouter for Phase 2 video investigation.
"""
import asyncio
import json
import logging
import os
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse

from icsi.investigation.schema import JobStartRequest, JobStatusResponse, ReportResponse
from icsi.investigation.store import get_job_store
from icsi.investigation.worker import run_investigation_job
from icsi.investigation.pdf_export import export_pdf

logger = logging.getLogger("icsi.investigation.router")
investigation_router = APIRouter(tags=["investigation"])

_FLAGS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "feature_flags.json",
)

def _check_enabled() -> None:
    try:
        with open(_FLAGS_PATH, "r", encoding="utf-8") as f:
            flags = json.load(f)
        if not flags.get("phase2_investigation", {}).get("enabled", False):
            raise HTTPException(
                status_code=503,
                detail="Phase 2 investigation is disabled in feature_flags.json."
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Flag read error: {exc}")

@investigation_router.post("/investigation/start", summary="Start video processing job")
async def start_job(body: JobStartRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    _check_enabled()
    store = get_job_store()
    
    if not os.path.exists(body.video_path):
        raise HTTPException(status_code=404, detail="Video file not found.")
        
    job = store.create_job(body.video_path)
    
    # Run in background
    background_tasks.add_task(run_investigation_job, job["id"])
    
    return {"status": "STARTED", "job_id": job["id"]}

@investigation_router.get("/investigation/status/{job_id}", response_model=JobStatusResponse, summary="Check job status")
async def get_status(job_id: str) -> Dict[str, Any]:
    _check_enabled()
    store = get_job_store()
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
        
    # parse result_json if available
    result = None
    if job.get("result_json"):
        result = json.loads(job["result_json"])
        
    return {
        "id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "video_path": job["video_path"],
        "error": job["error"],
        "result": result
    }

@investigation_router.get("/investigation/report/{job_id}/pdf", summary="Download PDF report")
async def download_pdf(job_id: str):
    _check_enabled()
    store = get_job_store()
    job = store.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "COMPLETED" or not job.get("result_json"):
        raise HTTPException(status_code=400, detail="Job is not completed yet.")
        
    result_data = json.loads(job["result_json"])
    
    reports_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "reports"
    )
    os.makedirs(reports_dir, exist_ok=True)
    pdf_path = os.path.join(reports_dir, f"report_{job_id}.pdf")
    
    export_pdf(result_data, pdf_path)
    
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=500, detail="Failed to generate PDF.")
        
    return FileResponse(pdf_path, media_type="application/pdf", filename=f"ICSI_Report_{job_id}.pdf")
