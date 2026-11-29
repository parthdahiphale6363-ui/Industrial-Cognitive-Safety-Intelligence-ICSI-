from icsi.incident_engine import get_incident_engine
from icsi.alert_cooldown import get_cooldown_manager
from icsi.severity_engine import SeverityEngine
from icsi.config import settings
from icsi.vlm_investigator import VLMInvestigator
from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, Response
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Any, Optional
import os
import requests

import numpy as np

# ── Innovation: Predictive Risk + WebSocket + Smart Grouping ──────────────────
from icsi.predictive_risk_engine import get_risk_engine
from icsi.ws_broadcaster import broadcaster, ws_endpoint, build_risk_update_event, build_burst_event, build_alert_event
from icsi.smart_alert_grouper import get_alert_grouper

def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    elif isinstance(obj, (tuple, set)):
        return [_sanitize_json_obj(v) for v in obj]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    return obj
from icsi.scene_graph_builder import SceneGraphBuilder
from icsi.baseline_risk_engine import BaselineRiskEngine
from icsi.multimodal_rag_compliance import MultimodalRAGCompliance
from icsi.ppe_analyzer import analyze_frame
from icsi import violation_store
from icsi.groq_service import query_groq, analyze_violation, analyze_compliance_summary, analyze_new_violation, analyze_detection_pattern, transcribe_audio, classify_distress, text_to_speech
from icsi import alert_triage
from icsi.yolo_detector import get_detector
from icsi.tracker import get_tracker
from icsi.events.router import events_router  # Phase 1: event store
from icsi.investigation.router import investigation_router # Phase 2: video investigation
from icsi.assistant.router import assistant_router # Phase 5: assistant
from icsi.investigator.router import investigator_router # Phase 5: investigator

app = FastAPI(
    title="Industrial Cognitive Safety Intelligence (ICSI) Gateway",
    description="REST API Gateway for real-time PPE detection, CCTV monitoring, and violation management.",
    version="3.1.0",
)

# ── WebSocket live event stream ───────────────────────────────────────────────
app.add_api_websocket_route("/ws/events", ws_endpoint)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

builder = SceneGraphBuilder()
risk_engine = BaselineRiskEngine()
rag_engine = MultimodalRAGCompliance()

static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")

dashboard_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
if os.path.exists(dashboard_dir):
    app.mount("/dashboard-ui", StaticFiles(directory=dashboard_dir, html=True), name="dashboard-ui")
app.include_router(events_router, prefix="/api/v1")  # Phase 1: event store
app.include_router(investigation_router, prefix="/api") # Phase 2: investigation
app.include_router(assistant_router, prefix="/api/v1") # Phase 5: assistant
app.include_router(investigator_router, prefix="/api/v1/investigator") # Phase 5: investigator
from icsi.rules.router import rules_router
app.include_router(rules_router, prefix="/api") # Phase 4: rules
try:
    from icsi.narration_routes import router as narration_router
    app.include_router(narration_router)
except Exception as err:
    print(f"NARRATION ROUTER ERROR: {err}")


@app.get("/")
def read_root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "ICSI Gateway Running. Place static/index.html to view dashboard."}

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


# ── Schemas ──────────────────────────────────────────────────────────────────

class DetectionItem(BaseModel):
    id: str
    label: str
    bbox: Tuple[float, float, float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)

class FrameRequest(BaseModel):
    detections: List[DetectionItem]
    machinery_status: Dict[str, str] = Field(default_factory=dict)

class ComplianceQueryRequest(BaseModel):
    query: str
    k: int = 2

class GroqLLMRequest(BaseModel):
    prompt: str
    system_prompt: Optional[str] = None

class QueryRegulationRequest(BaseModel):
    query: str
    k: int = 3

class TTSRequest(BaseModel):
    text: str

class PersonZoneSamples(BaseModel):
    id: str = "worker_1"
    score: float = 0.85
    bbox: List[float] = Field(default_factory=lambda: [0, 0, 100, 200])
    zone_samples: Dict[str, List[List[int]]] = Field(default_factory=dict)

class AnalyzePPERequest(BaseModel):
    persons: List[PersonZoneSamples]
    rules: Dict[str, bool] = Field(default_factory=lambda: {
        "hardhat": True, "vest": True, "mask": True, "glasses": False, "cell_phone": True
    })
    zone: str = "Live Camera"
    history: Dict[str, List[Dict]] = Field(default_factory=dict)
    timestamp: Optional[str] = None

class YOLOFrameRequest(BaseModel):
    image: str  # base64-encoded JPEG/PNG frame
    rules: Dict[str, bool] = Field(default_factory=lambda: {
        "hardhat": True, "vest": True, "mask": True, "glasses": False, "cell_phone": True
    })
    zone: str = "Live Camera"
    frame_id: int = 0
    apply_clahe: bool = True
    clahe_clip: float = 2.0

class ViolationCreate(BaseModel):
    cam_zone: str = "Live Camera"
    subject: str = "Person"
    violations: List[str] = Field(default_factory=list)
    details: str = ""
    confidence: str = "0%"
    image_src: str = ""
    risk_level: str = "MEDIUM"
    osha_refs: List[str] = Field(default_factory=list)
    request_ai: bool = True

class ViolationUpdate(BaseModel):
    status: Optional[str] = None
    ai_remediation: Optional[str] = None
    details: Optional[str] = None

class ComplianceStatsRequest(BaseModel):
    workers: int = 0
    violations_today: int = 0
    compliance_pct: float = 100.0
    cameras: int = 0
    risk_level: str = "LOW"


# ── Health ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    stats = violation_store.get_stats()
    detector = get_detector()
    tracker = get_tracker()
    return {
        "status": "HEALTHY",
        "version": "3.0.0",
        "engines": {
            "scene_graph_builder": "OK",
            "risk_engine": "OK",
            "ppe_analyzer": "OK",
            "yolo_detector": "OK" if detector.model_loaded else "FALLBACK (HSV only)",
            "yolo_model": detector.model_name if detector.model_loaded else "Not loaded",
            "tracker": "OK",
            "tracker_stats": tracker.get_stats(),
            "rag_compliance": "OK" if rag_engine.vector_store is not None else "ERROR",
            "groq_ai": "OK" if os.environ.get("GROQ_API_KEY") else "FALLBACK",
        },
        "violations": stats,
    }


# ── PPE Analysis (core real-time endpoint) ───────────────────────────────────

@app.post("/api/analyze-ppe")
def api_analyze_ppe(req: AnalyzePPERequest):
    """
    Server-side ensemble PPE analysis with HSV color profiling,
    temporal smoothing, and OSHA standard mapping.
    """
    try:
        payload = req.model_dump()
        result = analyze_frame(payload)

        # Attach RAG regulations for any violations found
        for person in result.get("persons", []):
            if not person.get("compliant"):
                missing_labels = ", ".join(person.get("missing_ppe", []))
                regs = rag_engine.query_compliance(
                    f"PPE requirement for {missing_labels}", k=2
                )
                person["regulations"] = regs

        return {"status": "SUCCESS", **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PPE analysis failed: {str(e)}")


# ── YOLOv8 Detection + Tracker (primary real-time endpoint) ──────────────────

@app.post("/api/detect-yolo")
def api_detect_yolo(req: YOLOFrameRequest):
    """
    Primary detection endpoint using YOLOv8 + ByteTrack tracker.
    Accepts base64 frame, runs CLAHE → YOLO inference → tracker association.
    Returns tracked workers with persistent IDs, compliance status, and motion trails.
    Falls back to HSV-only analysis if YOLO model is unavailable.
    """
    try:
        detector = get_detector()
        tracker = get_tracker()

        # Decode base64 image
        image = detector.decode_base64_image(req.image)
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to decode image")

        # Run YOLO detection + PPE analysis
        analysis = detector.analyze_workers(
            image,
            rules=req.rules,
            apply_clahe=req.apply_clahe,
        )

        # Run tracker association for persistent IDs
        tracked_workers = tracker.update(analysis["workers"])

        # Process through IncidentEngine (pose, temporal behavior, severity classification, deduplication)
        inc_engine = get_incident_engine()
        inc_results = inc_engine.process_frame_workers(
            image=image,
            tracked_workers=tracked_workers,
            zone=req.zone,
            frame_id=req.frame_id,
        )

        processed_workers = inc_results["processed_workers"]

        # Attach RAG regulations for violations
        for worker in processed_workers:
            if not worker.get("compliant"):
                missing_labels = ", ".join(worker.get("missing_ppe", []))
                try:
                    regs = rag_engine.query_compliance(
                        f"PPE requirement for {missing_labels}", k=2
                    )
                    worker["regulations"] = regs
                except Exception:
                    worker["regulations"] = []

        active_emergencies = inc_results["active_emergencies"]
        safety_alerts = inc_results["safety_alerts"]
        routine_violations = inc_results["routine_violations"]
        try:
            from icsi.narration_hooks import apply_narration_hooks
            apply_narration_hooks(processed_workers, active_emergencies, safety_alerts, routine_violations)
        except Exception:
            pass

        # ── INNOVATION: Predictive Risk Scoring ───────────────────────────────
        risk_engine_inst = get_risk_engine()
        scored_workers = []
        for worker in processed_workers:
            worker["zone"] = req.zone
            scored = risk_engine_inst.score_worker(worker)
            scored_workers.append(scored)
            # Record violation events for burst detection
            if not worker.get("compliant", True) or worker.get("emergency_type"):
                risk_engine_inst.record_zone_event(req.zone)

        # ── INNOVATION: Smart Alert Grouping ─────────────────────────────────
        grouper = get_alert_grouper()
        new_alerts_for_ws = []
        for alert in safety_alerts + active_emergencies:
            result = grouper.ingest(alert)
            if result["is_new"] or result["escalated"]:
                new_alerts_for_ws.append(result["group"])

        # ── INNOVATION: Anomaly Burst Detection ───────────────────────────────
        burst_info = risk_engine_inst.check_zone_burst(req.zone)

        # ── INNOVATION: WebSocket Push ────────────────────────────────────────
        try:
            ws_payload = build_risk_update_event(scored_workers, req.zone, req.frame_id)
            broadcaster.broadcast_sync(ws_payload)
            if burst_info["is_burst"]:
                broadcaster.broadcast_sync(build_burst_event(req.zone, burst_info))
            for grp_alert in new_alerts_for_ws:
                broadcaster.broadcast_sync(build_alert_event(grp_alert))
        except Exception as _ws_err:
            pass  # WS errors must not break the HTTP response

        total_workers = len(scored_workers)
        total_viol = len(routine_violations) + sum(1 for w in scored_workers if not w.get("compliant", True))
        total_alerts = len(safety_alerts)
        total_emergencies = len(active_emergencies)
        compliant_count = max(0, total_workers - total_viol)

        return _sanitize_json_obj({
            "status": "SUCCESS",
            "engine": "yolo" if detector.model_loaded else "hsv_fallback",
            "model": detector.model_name,
            "zone": req.zone,
            "frame_id": req.frame_id,
            "workers": scored_workers,
            "fire_hazard": inc_results.get("fire_hazard", {}),
            "all_detections": analysis.get("all_detections", []),
            "emergencies": active_emergencies,
            "safety_alerts": safety_alerts,
            "routine_violations": routine_violations,
            "burst_info": burst_info,
            "summary": {
                "total_persons": total_workers,
                "violations": total_viol,
                "safety_alerts": total_alerts,
                "emergencies": total_emergencies,
                "compliant": compliant_count,
                "compliance_pct": round((compliant_count / max(total_workers, 1)) * 100, 1),
                "avg_risk_score": round(
                    sum(w.get("risk_score", 0) for w in scored_workers) / max(total_workers, 1), 1
                ),
            },
            "tracker_stats": tracker.get_stats(),
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"YOLO detection failed: {str(e)}")


@app.post("/api/tracker/reset")
def api_tracker_reset():
    """Reset the tracker state (clears all tracks and IDs)."""
    tracker = get_tracker()
    tracker.reset()
    return {"status": "SUCCESS", "message": "Tracker reset"}


# ── Violations CRUD ──────────────────────────────────────────────────────────

@app.get("/api/violations")
def api_list_violations(
    search: Optional[str] = Query(None),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    zone: Optional[str] = Query(None),
):
    records = violation_store.get_all(search, from_date, to_date, zone)
    return {"status": "SUCCESS", "records": records, "count": len(records)}


@app.get("/api/violations/stats")
def api_violation_stats():
    return {"status": "SUCCESS", **violation_store.get_stats()}


@app.post("/api/violations")
def api_create_violation(req: ViolationCreate):
    record = req.model_dump()
    ai_text = ""
    if req.request_ai and req.violations:
        conf_num = float(req.confidence.replace("%", "") or "0")
        ai_result = analyze_violation(req.violations, req.cam_zone, conf_num)
        ai_text = ai_result.get("analysis", "")
        record["ai_remediation"] = ai_text

    saved = violation_store.create(record)
    return {"status": "SUCCESS", "record": saved, "ai_remediation": ai_text}


@app.get("/api/violations/{violation_id}")
def api_get_violation(violation_id: str):
    record = violation_store.get_by_id(violation_id)
    if not record:
        raise HTTPException(status_code=404, detail="Violation not found")
    return {"status": "SUCCESS", "record": record}


@app.patch("/api/violations/{violation_id}")
def api_update_violation(violation_id: str, req: ViolationUpdate):
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    record = violation_store.update(violation_id, updates)
    if not record:
        raise HTTPException(status_code=404, detail="Violation not found")
    return {"status": "SUCCESS", "record": record}


@app.delete("/api/violations/{violation_id}")
def api_delete_violation(violation_id: str):
    if not violation_store.delete(violation_id):
        raise HTTPException(status_code=404, detail="Violation not found")
    return {"status": "SUCCESS", "deleted": violation_id}


@app.delete("/api/violations")
def api_clear_violations():
    count = violation_store.delete_all()
    return {"status": "SUCCESS", "deleted_count": count}


@app.post("/api/violations/{violation_id}/remediate")
def api_remediate_violation(violation_id: str):
    record = violation_store.get_by_id(violation_id)
    if not record:
        raise HTTPException(status_code=404, detail="Violation not found")
    conf = float(str(record.get("confidence", "0")).replace("%", "") or "0")
    ai_result = analyze_violation(
        record.get("violations", []),
        record.get("cam_zone", "Unknown"),
        conf,
    )
    remediation = ai_result.get("analysis", "")
    violation_store.update(violation_id, {"ai_remediation": remediation})
    return {"status": "SUCCESS", "ai_remediation": remediation, "model": ai_result.get("model")}


class ViolationAlertRequest(BaseModel):
    missing_ppe: List[str]
    zone: str = "Live Camera"
    worker_count: int = 1
    frame_count: int = 0

class SentinelVisionRequest(BaseModel):
    image: str

@app.post("/api/sentinel/vision")
def api_sentinel_vision(req: SentinelVisionRequest):
    from icsi.groq_service import sentinel_analyze_vision
    return sentinel_analyze_vision(req.image)

@app.post("/api/vision/analyze_worker")
def api_analyze_worker_vision(req: SentinelVisionRequest):
    from icsi.groq_service import analyze_vision_frame
    return analyze_vision_frame(req.image)

class SentinelVoiceRequest(BaseModel):
    transcription: str
    event_buffer: list[Dict[str, Any]] = Field(default_factory=list)

@app.post("/api/sentinel/voice")
def api_sentinel_voice(req: SentinelVoiceRequest):
    from icsi.groq_service import sentinel_voice_reasoning
    return sentinel_voice_reasoning(req.transcription, req.event_buffer)

class DetectionPatternRequest(BaseModel):
    violation_history: List[Dict[str, Any]] = Field(default_factory=list)
    worker_count: int = 0
    frame_count: int = 0
    zone: str = "Live Camera"

@app.post("/api/violation-alert")
def api_violation_alert(req: ViolationAlertRequest):
    """Triggered by the camera the moment a new PPE violation is detected."""
    return analyze_new_violation(req.missing_ppe, req.zone, req.worker_count, req.frame_count)

@app.post("/api/detection-pattern")
def api_detection_pattern(req: DetectionPatternRequest):
    """Called every 30s to provide a situational advisor report."""
    return analyze_detection_pattern(req.violation_history, req.worker_count, req.frame_count, req.zone)

@app.post("/api/compliance-briefing")
def api_compliance_briefing(req: ComplianceStatsRequest):
    result = analyze_compliance_summary(req.model_dump())
    return result

@app.get("/api/proxy-stream")
def proxy_stream(url: str):
    def generate():
        try:
            with requests.get(url, stream=True, timeout=10) as r:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        yield chunk
        except Exception as e:
            print(f"Proxy stream error: {e}")
            yield b""
            
    # Try to fetch the header to get the correct boundary, or default to mixed-replace
    try:
        head = requests.get(url, stream=True, timeout=5)
        content_type = head.headers.get("content-type", "multipart/x-mixed-replace; boundary=--myboundary")
        head.close()
    except:
        content_type = "multipart/x-mixed-replace; boundary=--myboundary"

    return StreamingResponse(generate(), media_type=content_type)

# ── Emergency Alerts (Management & Dashboard Polling) ────────────────────────────

@app.get("/api/emergencies")
def get_emergencies_endpoint():
    cm = get_cooldown_manager()
    emergencies = cm.get_emergencies()
    alerts = cm.get_safety_alerts()
    violations = cm.get_routine_violations()
    return _sanitize_json_obj({
        "status": "SUCCESS",
        "emergencies": emergencies,
        "safety_alerts": alerts,
        "routine_violations": violations,
        "counts": {
            "emergencies": len(emergencies),
            "safety_alerts": len(alerts),
            "routine_violations": len(violations),
        }
    })

@app.post("/api/emergencies/{incident_id}/acknowledge")
def acknowledge_emergency_endpoint(incident_id: str):
    cm = get_cooldown_manager()
    success = cm.acknowledge_incident(incident_id)
    if not success:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"status": "SUCCESS", "incident_id": incident_id, "action": "ACKNOWLEDGED"}

@app.post("/api/emergencies/{incident_id}/dismiss")
def dismiss_emergency_endpoint(incident_id: str):
    cm = get_cooldown_manager()
    success = cm.dismiss_incident(incident_id)
    if not success:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"status": "SUCCESS", "incident_id": incident_id, "action": "DISMISSED"}

@app.post("/api/emergencies/{incident_id}/investigate")
def investigate_emergency_endpoint(incident_id: str):
    cm = get_cooldown_manager()
    inc = cm.get_incident(incident_id)
    if not inc:
        # Fallback: construct incident payload from incident_id
        parts = incident_id.split("-")
        worker_id = "W-001"
        event_type = "SAFETY_INCIDENT"
        for p in parts:
            if p.startswith("W-"):
                worker_id = p
            elif p in ("FALL", "COLLAPSE", "PPE", "IMMOBILITY", "SLEEPING", "POSTURE", "CELL_PHONE_USE"):
                event_type = p

        inc = {
            "incident_id": incident_id,
            "worker_id": worker_id,
            "type": event_type,
            "severity": "EMERGENCY" if event_type in ("FALL", "COLLAPSE") else "SAFETY_ALERT",
            "zone": "Video Upload / Live Camera",
            "evidence": [f"Telemetry log for event {incident_id}"],
            "pose_data": {},
        }

    from icsi.investigator.agent import InvestigatorAgent
    agent = InvestigatorAgent()

    # Generate structured evidence-grounded report
    struct_res = agent.run_incident_investigation(inc)

    # Generate LLM reasoning report with skip_verification=True
    prompt = f"Investigate safety incident {incident_id} involving worker {inc.get('worker_id')} in {inc.get('zone')}. Event type: {inc.get('type')}."
    llm_res = agent.run_investigation(prompt, skip_verification=True)

    final_report = struct_res.get("report") or llm_res.get("report") or llm_res.get("raw_report") or "Investigation complete."

    return {
        "status": "SUCCESS",
        "incident_id": incident_id,
        "investigation": {
            "report": final_report,
            "raw_report": llm_res.get("raw_report"),
            "structured": struct_res,
        }
    }

# ── Emergency Alerts (Distress) ──────────────────────────────────────────────────

@app.post("/api/audio-distress")
async def process_audio_distress(zone: str = Form(...), audio: UploadFile = File(...)):
    from icsi import groq_service
    audio_bytes = await audio.read()
    transcribe_result = groq_service.transcribe_audio(audio_bytes)
    
    if transcribe_result.get("status") != "SUCCESS":
        return transcribe_result
        
    transcript = transcribe_result["data"].get("text", "")
    
    # Fast local keyword pre-filter
    if not alert_triage.match_distress_keywords(transcript):
        return {"status": "SUCCESS", "message": "No distress keywords found", "transcript": transcript}
        
    # Groq LLM Distress Classifier
    # Normally we'd pass the actual zone state, for now we pass a dummy state or None
    classification = groq_service.classify_distress(transcript, zone_state={"zone": zone})
    
    if classification.get("status") != "SUCCESS":
        return classification
        
    data = classification["data"]
    if data.get("is_distress"):
        # Feed into triage layer
        queued = await alert_triage.triage_alert(zone, data)
        return {"status": "SUCCESS", "distress": True, "queued": queued, "data": data, "transcript": transcript}
        
    return {"status": "SUCCESS", "distress": False, "data": data, "transcript": transcript}

@app.get("/api/emergency-alerts")
async def get_emergency_alerts():
    alerts = await alert_triage.get_active_alerts()
    return {"status": "SUCCESS", "alerts": alerts}

@app.patch("/api/emergency-alerts/{alert_id}")
async def patch_emergency_alert(alert_id: str, status: str = Query(...)):
    success = await alert_triage.update_alert_status(alert_id, status)
    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": "SUCCESS"}

@app.post("/api/tts")
def generate_tts(req: TTSRequest):
    result = text_to_speech(req.text)
    if result.get("status") == "SUCCESS":
        return Response(content=result["audio"], media_type="audio/mpeg")
    raise HTTPException(status_code=500, detail=result.get("error", "TTS Failed"))

# ── Legacy / existing endpoints ────────────────────────────────────────────────

@app.post("/process-frame")
def process_frame(request: FrameRequest):
    try:
        detections_list = [det.model_dump() for det in request.detections]
        scene_graph = builder.build(detections_list, request.machinery_status)
        serialized_graph = builder.serialize_graph(scene_graph)
        risk_profiles = risk_engine.evaluate_risk(scene_graph)
        compliance_plans = {}
        for worker_id, profile in risk_profiles.items():
            compliance_plans[worker_id] = rag_engine.generate_mitigation_plan(worker_id, profile)
        return {
            "scene_graph": serialized_graph,
            "risk_profiles": risk_profiles,
            "compliance_mitigations": compliance_plans,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline processing failed: {str(e)}")


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


@app.post("/groq-ai")
def query_groq_ai(req: GroqLLMRequest):
    return query_groq(req.prompt, req.system_prompt)


@app.post("/query-regulation")
def query_regulation(req: QueryRegulationRequest):
    try:
        matches = rag_engine.query_compliance(req.query, k=req.k)
        return {"status": "SUCCESS", "matches": matches}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Regulation query failed: {str(e)}")


# ─── Phase 10: Dashboard Prototyping ──────────────────────────────────────────

import json
from fastapi.staticfiles import StaticFiles

def run_video(path: str, show: bool = False):
    """Prototype stub for video processing pipeline."""
    # In a real implementation, this loops cv2.VideoCapture and calls get_detector()
    pass

@app.get("/api/features")
def api_get_features():
    feature_flags_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "feature_flags.json")
    if not os.path.exists(feature_flags_path):
        return {}
    with open(feature_flags_path, "r") as f:
        return json.load(f)

from fastapi import UploadFile, File
import shutil

@app.post("/api/process_video")
async def api_process_video(file: Optional[UploadFile] = File(None), path: Optional[str] = None):
    if path:
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="Video file not found")
        try:
            from icsi.yolo_detector import run_video
        except ImportError:
            try:
                from icsi.api_gateway import run_video
            except ImportError:
                def run_video(*args, **kwargs): pass
        run_video(path, show=False)
        return {"status": "SUCCESS", "path": path}
    elif file and file.filename:
        upload_dir = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        temp_path = os.path.join(upload_dir, file.filename)
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {"status": "SUCCESS", "filename": file.filename, "path": temp_path}
    else:
        raise HTTPException(status_code=400, detail="Either file upload or video path must be provided")

# ==============================================================
# PHASE 4: NATURAL LANGUAGE RULE COMPILER
# ==============================================================
from icsi.condition.rule_compiler import generate_python_ast

class RuleRequest(BaseModel):
    rule_text: str

@app.post("/api/v1/rules/compile", tags=["Phase 4: NL Rules"])
def api_compile_rule(req: RuleRequest):
    """Compiles a natural language rule into an executable Python AST evaluator."""
    try:
        code = generate_python_ast(req.rule_text)
        return {"status": "SUCCESS", "compiled_code": code}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ─── Innovation: Risk Scores & Burst Status REST endpoints ────────────────────

@app.get("/api/risk-scores")
def api_get_risk_scores():
    """Return current active grouped alerts for dashboard polling fallback."""
    grouper = get_alert_grouper()
    return {"status": "SUCCESS", "groups": grouper.get_active_groups()}


@app.get("/api/alerts/grouped")
def api_get_grouped_alerts():
    """Return all deduplicated active alert groups."""
    grouper = get_alert_grouper()
    return {
        "status": "SUCCESS",
        "groups": grouper.get_active_groups(),
        "count": len(grouper.get_active_groups()),
    }


@app.get("/api/burst-status")
def api_burst_status(zone: str = Query("Live Camera")):
    """Check anomaly burst status for a given zone."""
    risk_engine_inst = get_risk_engine()
    burst_info = risk_engine_inst.check_zone_burst(zone)
    return {"status": "SUCCESS", "zone": zone, **burst_info}


@app.get("/api/ws-clients")
def api_ws_clients():
    """Return the number of active WebSocket dashboard clients."""
    return {"status": "SUCCESS", "connected_clients": broadcaster.client_count}


@app.get("/api/config")
def api_get_config():
    """Get active platform configuration settings."""
    return {"status": "SUCCESS", "config": settings.to_dict()}
