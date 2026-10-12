import os
import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import groq
from icsi.investigator.agent import InvestigatorAgent, Verifier

investigator_router = APIRouter()

class InvestigationRequest(BaseModel):
    incident_description: str
    skip_verification: bool = False

class InvestigationResponse(BaseModel):
    report: str
    tool_trace: List[Dict[str, Any]]
    error: Optional[str] = None
    raw_report: Optional[str] = None

@investigator_router.post("/investigate", response_model=InvestigationResponse)
async def investigate_incident(req: InvestigationRequest):
    """
    Main agent endpoint. Handles Groq API errors.
    """
    agent = InvestigatorAgent()
    try:
        result = agent.run_investigation(req.incident_description, skip_verification=req.skip_verification)
        return InvestigationResponse(**result)
    except groq.RateLimitError as e:
        raise HTTPException(status_code=429, detail=f"Groq Rate Limit Exceeded: {str(e)}")
    except (groq.APIConnectionError, groq.APIStatusError) as e:
        raise HTTPException(status_code=503, detail=f"Groq API Error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@investigator_router.get("/clip")
async def download_clip(path: str):
    """Helper route to securely serve the file path returned by get_clip via FileResponse."""
    config_path = "icsi/investigator/config.json"
    allowed_dir = "/data/clips"
    try:
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
                allowed_dir = config.get("clips_directory", "/data/clips")
    except Exception:
        pass
        
    allowed_dir_real = os.path.realpath(allowed_dir)
    requested_path_real = os.path.realpath(path)
    
    if not requested_path_real.startswith(allowed_dir_real):
        raise HTTPException(status_code=403, detail="Path traversal detected or path not allowed.")
        
    if not os.path.exists(requested_path_real):
        raise HTTPException(status_code=404, detail="Clip not found.")
        
    return FileResponse(requested_path_real)
