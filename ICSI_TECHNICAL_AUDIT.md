# ICSI (Industrial Cognitive Safety Intelligence) — Complete Technical Audit

**Audit Scope:** Full-stack read-only technical audit of backend (`icsi/`), frontend (`static/`), configuration, dependencies, training pipeline (`training/`), and test suite (`tests/`).  
**Important Note:** Every finding below is verified directly against source code and actual test runs. No secrets, API keys, or tokens are exposed in this document.

---

## 1. Complete Project Architecture

ICSI is structured as a **FastAPI monolith** (`icsi/api_gateway.py`, v3.1.0) serving a vanilla JS/HTML5 Canvas single-page dashboard (`static/index.html`, `static/app.js`). Internally, the codebase contains **two parallel safety pipelines** (a live frame-by-frame pipeline and a batch/investigation pipeline), an optional **Narration + AI Verification layer**, and several **prototype/stubbed subsystems** (GNN, Causal, Rules DSL, Agentic Investigator).

```
+-----------------------------------------------------------------------------------+
|                        FRONTEND (static/index.html + static/app.js)               |
|  - Live Detection: TF.js COCO-SSD + MoveNet + HSV + /api/detect-yolo (every 3rd) |
|  - CCTV Monitor:   TF.js COCO-SSD + HSV only (500ms loop, no YOLO backend call)  |
|  - Video Upload:   /api/detect-yolo (every 3rd frame) or COCO-SSD fallback       |
|  - Polling:        /api/emergencies (3s), /health (10s)  [WebSocket /ws unused]  |
+-----------------------------------------+-----------------------------------------+
                                          | HTTP REST (CORS: *, unauthenticated)
                                          v
+-----------------------------------------------------------------------------------+
|                        FASTAPI GATEWAY (icsi/api_gateway.py)                      |
|  POST /api/detect-yolo                                                            |
|   ├── YOLODetector (icsi/yolo_detector.py): CLAHE + YOLOv8 PPE + COCO phone       |
|   ├── ByteTracker (icsi/tracker.py): 8-state Kalman + single-stage IoU            |
|   ├── IncidentEngine (icsi/incident_engine.py):                                   |
|   │     ├── PoseEstimator (icsi/pose_estimator.py): per-worker yolov8n-pose crop  |
|   │     ├── TemporalWorkerState (icsi/temporal_engine.py): fall/lying/sleep/phone |
|   │     ├── FireDetector (icsi/fire_detector.py): HSV + RGB flame heuristics      |
|   │     └── SeverityEngine + AlertCooldownManager + AlertProviderRegistry         |
|   ├── MultimodalRAGCompliance (icsi/multimodal_rag_compliance.py): MiniLM + FAISS |
|   ├── Narration & AI Layer (icsi/narration_hooks.py -> ai_layer/queue_worker.py)  |
|   └── PredictiveRiskEngine + SmartAlertGrouper + WebSocketBroadcaster             |
|                                                                                   |
|  Unconditionally Mounted Routers (despite feature_flags.json all "enabled": false)|
|   ├── /api/v1/events/*       (icsi/events/router.py -> gated 503 by flag)         |
|   ├── /api/investigation/*   (icsi/investigation/router.py -> gated 503 by flag)  |
|   ├── /api/v1/assistant/*    (icsi/assistant/router.py -> Groq SSE chat)          |
|   ├── /api/v1/investigator/* (icsi/investigator/router.py -> Agentic RAG)         |
|   ├── /api/rules/*           (icsi/rules/router.py -> in-memory DSL)              |
|   └── /api/incidents/*, /api/ai-layer/* (icsi/narration_routes.py -> Admin token) |
+-----------------------------------------+-----------------------------------------+
                                          |
          +-------------------------------+-------------------------------+
          v                               v                               v
 data/violations.json             data/icsi_events.db              data/feedback.db
 (JSON + threading.Lock)          (SQLite: Events + Jobs)          (SQLite: Admin labels)
```

---

## 2. File-by-File Explanation of Important Modules

### Core Detection, Tracking & Behavior (`icsi/`)
| File | Role | Key Classes / Functions | Notes |
|---|---|---|---|
| `icsi/yolo_detector.py` | Primary PPE & person detector | `YOLODetector`, `apply_clahe()`, `detect_frame()`, `_detect_cell_phones()`, `analyze_workers()`, `_hsv_fallback()` | Loads `icsi/models/ppe_construction_safety.pt`; runs secondary `yolov8n.pt` for cell phones. |
| `icsi/ppe_analyzer.py` | HSV color-profile PPE classifier | `PPE_HSV_PROFILES`, `analyze_zone_pixels()`, `analyze_frame()`, `analyze_person()` | Used both as `_hsv_fallback` in YOLO pipeline and standalone in `/api/analyze-ppe`. |
| `icsi/tracker.py` | Multi-object tracker | `KalmanFilter`, `Track`, `ByteTracker` | 8-state Kalman + single-stage IoU Hungarian/greedy matching (`confirm_hits=3`, `max_lost_age=30`). |
| `icsi/pose_estimator.py` | Live per-worker pose estimation | `PoseEstimator`, `estimate_pose()`, `_detect_phone_gesture()`, `_analyze_posture()`, `_generate_geometric_keypoints()` | Crops each worker (+10% pad) and runs `yolov8n-pose.pt` per worker. |
| `icsi/temporal_engine.py` | Live behavior state machine | `WorkerFrameSnapshot`, `TemporalWorkerState`, `TemporalEngine` | Evaluates `FALL`, `PROLONGED_LYING`, `PROLONGED_IMMOBILITY`, `POSSIBLE_SLEEPING`, `ABNORMAL_POSTURE`, `CELL_PHONE_USE`. |
| `icsi/fire_detector.py` | Flame detector | `FireDetector.detect()` | HSV + RGB flame mask with morphological filtering; **smoke not implemented**. |
| `icsi/activity_labeler.py` | Observational posture labeler | `label_activity()` | Labels `standing`, `walking`, `bending`, `crouching`, `lying`, `still`, `unknown` when narration/AI flags are on. |

### Risk, Incident, Governance & AI (`icsi/`)
| File | Role | Key Classes / Functions | Notes |
|---|---|---|---|
| `icsi/incident_engine.py` | Orchestrates pose, behavior, fire, triage | `IncidentEngine.process_frame_workers()` | Central coordinator invoked by `/api/detect-yolo`. |
| `icsi/severity_engine.py` | 3-tier severity classifier | `SeverityEngine.classify()`, `format_incident()` | Maps events to Level 1 (`VIOLATION`), 2 (`SAFETY_ALERT`), 3 (`EMERGENCY`). |
| `icsi/alert_cooldown.py` | Incident deduplication | `AlertCooldownManager.process_event()` | In-memory 15s cooldown & 30s repeat window. |
| `icsi/predictive_risk_engine.py` | 0–100 worker & zone risk scorer | `PredictiveRiskEngine.score_worker()`, `check_zone_burst()` | Combines PPE, pose, fall, velocity, and zone burst anomaly. |
| `icsi/smart_alert_grouper.py` | Alert correlation & storm suppression | `SmartAlertGrouper.ingest()` | In-memory 30s grouping window; duplicates `AlertCooldownManager`. |
| `icsi/scene_graph_builder.py` | Spatial relationship graph | `SceneGraphBuilder.build()` | `nx.DiGraph` (`close_to`, `wearing`); only used in legacy `/process-frame`. |
| `icsi/baseline_risk_engine.py` | Deterministic TTC & risk sigmoid | `BaselineRiskEngine.calculate_ttc()`, `evaluate_risk()` | Only used in legacy `/process-frame`. |
| `icsi/multimodal_rag_compliance.py` | OSHA/ISO FAISS retriever | `MultimodalRAGCompliance.query_compliance()`, `generate_mitigation_plan()` | CPU `all-MiniLM-L6-v2` + 5 hardcoded compliance `Document`s. |
| `icsi/groq_service.py` | Groq LLM, Whisper, TTS, Vision | `query_groq()`, `classify_distress()`, `analyze_vision_frame()`, `chat_stream()` | Multiple Groq models; falls back to `_fallback_analysis()` without key. |
| `icsi/narration_engine.py` | Factual template narration | `build_narration()` | Strictly uses measured fields (time, zone, worker, torso angle, OSHA). |
| `icsi/narration_hooks.py` | Additive narration/AI hook | `apply_narration_hooks()` | Runs only if `ICSI_NARRATION_ENABLED` or `ICSI_AI_LAYER_ENABLED` is true. |
| `icsi/narration_routes.py` | Admin feedback & metrics API | `verify_admin()`, `get_incident_narration()`, `submit_incident_feedback()` | Enforces `X-Admin-Token` against `ADMIN_TOKEN`. |
| `icsi/ai_layer/*` | Background AI verification | `providers.py`, `privacy.py`, `guard.py`, `verifier.py`, `queue_worker.py`, `metrics.py` | Async worker with circuit breaker, daily cap, Level-3 veto, Haar face blur. |

### Secondary / Batch / Prototype Subsystems (`icsi/`)
| Directory / File | Role | Status |
|---|---|---|
| `icsi/events/*` | SQLite hash-chained event store & `/api/v1/events/*` | Implemented, but gated off (`503`) by `feature_flags.json["phase1_events"]["enabled"] = false`. |
| `icsi/investigation/*` | Whole-video background worker, stitching, PDF export | Implemented, but gated off (`503`) by `feature_flags.json["phase2_investigation"]["enabled"] = false`. |
| `icsi/condition/*` | Alternate `PoseAnalyzer` + `ConditionStateMachine` | Used by `investigation/worker.py` and `condition/evaluator.py`, separate from live `temporal_engine.py`. |
| `icsi/investigator/*` | Agentic investigator (`InvestigatorAgent`, `Verifier`) | Mounted at `/api/v1/investigator`; 4 of 6 tools in `tools.py` are stubs/mocks. |
| `icsi/rules/*` | Natural-language safety rule DSL + compiler + backtest | Mounted at `/api/rules/*`; `ACTIVE_RULES` is never evaluated in live detection; backtester uses mock data. |
| `icsi/gnn_risk_predictor.py` | ST-GCN spatio-temporal risk model | Not wired into `api_gateway.py`; `predict_temporal_collision()` returns `[]`. |
| `icsi/causal/*` | DoWhy causal analyzer | `DatasetBuilder.build_time_windows()` returns empty DataFrame. |
| `icsi/vlm_investigator.py` | VLM investigator wrapper | Imported in `api_gateway.py` L5, never called. |

---

## 3. Actual Implemented vs Planned Features

| Feature | Documented / Advertised | Actual Implementation Status in Code |
|---|---|---|
| **YOLO PPE Detection** | YOLOv8 PPE detection (hardhat, vest, mask, glasses) | **Implemented** (`icsi/yolo_detector.py` using `ppe_construction_safety.pt` + HSV fallback). |
| **Worker Tracking** | ByteTrack multi-object tracking | **Partial** (`icsi/tracker.py` implements single-stage IoU + Kalman, without ByteTrack's 2nd-stage low-confidence association). |
| **Fall / Lying / Sleeping / Posture** | Temporal behavior monitoring | **Implemented twice** (`temporal_engine.py` live + `condition/state_machine.py` batch), with threshold/logic bugs detailed below. |
| **Cell Phone Detection** | YOLO + pose gesture cell-phone detection | **Broken in live flow**: `ByteTracker` drops `has_cell_phone`, and `YOLOFrameRequest.rules` omits `"cell_phone"` by default. |
| **Fire & Smoke Detection** | Fire and smoke detection | **Fire partial / Smoke missing**: `FireDetector.detect()` uses HSV+RGB color masks for `FLAME` only; **0 lines of smoke, spark, or steam/dust logic**. |
| **Danger Zones (Polygons)** | Custom spatial danger zones | **Partial**: Only in `condition/state_machine.py` (`rest_zones`); **absent** from live `api_gateway.py`, `SceneGraphBuilder`, and `BaselineRiskEngine`. |
| **Time-to-Collision (TTC) & Scene Graph** | Real-time scene graph & TTC | **Disconnected from live loop**: Only in legacy `POST /process-frame` and gated `/api/v1/events/ttc`, not `/api/detect-yolo`. |
| **WebSocket Real-Time Push** | Live WS alerts via `/ws/events` | **Backend only**: `ws_broadcaster.py` broadcasts, but `static/app.js` **never opens a WebSocket** (polls `/api/emergencies` every 3s). |
| **Video Processing Endpoint** | `/api/process_video` | **Stubbed for server paths**: `run_video()` in `api_gateway.py` L701–704 is an empty `pass` stub. |
| **Rules DSL / Causal / GNN** | Dynamic safety rules, DoWhy causal, ST-GCN GNN | **Prototype / Stubbed**: Not integrated into live `/api/detect-yolo` detection pipeline. |
| **Feature Flags (`feature_flags.json`)** | 9 phase toggles | **Inconsistent**: Only `events` and `investigation` routers enforce flags; other phase routers mount unconditionally. |

---

## 4. Detection Pipeline Explanation

### A. PPE Detection (`icsi/yolo_detector.py`, `icsi/ppe_analyzer.py`)
1. **Preprocessing:** `apply_clahe()` (`icsi/yolo_detector.py` L260–282) converts BGR -> LAB and applies CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) on the L channel.
2. **Inference:** `detect_frame()` (L307–385) runs `self.model(image, conf=0.10, iou=0.45, imgsz=640)`, maps raw class names via `PPE_CLASS_MAP` (L20–116), and filters by `CLASS_CONFIDENCE_THRESHOLDS` (L119–133: `0.15` for hardhat/vest/mask, `0.20` for glasses, `0.25` for cell_phone, `0.35` for person).
3. **Association:** `analyze_workers()` (L464–639) deduplicates persons (`_filter_duplicate_persons`, IoU `0.45`), expands each worker bbox by 15%, and matches PPE items with `_bbox_overlap_ratio >= 0.1` (`intersection / min(area_a, area_b)`). Highest-confidence positive vs negative wins.
4. **HSV Fallback:** If YOLO produces neither positive nor negative detection for a required item, `_hsv_fallback()` (L682–733) crops an upper/mid/face region, subsamples up to 200 pixels, and calls `ppe_analyzer.analyze_zone_pixels()` (pure-Python `colorsys.rgb_to_hsv` loop) against `PPE_HSV_PROFILES`.
5. **Temporal Verification:** **None** in `/api/detect-yolo` (`IncidentEngine` fires `PPE_VIOLATION` on a single frame, then throttles via 15s `AlertCooldownManager`).

### B. Behavioral Detection (`icsi/pose_estimator.py`, `icsi/temporal_engine.py`, `icsi/tracker.py`)
1. **Tracking:** `ByteTracker.update()` predicts Kalman boxes and matches detections via single-stage `1 - IoU` (`iou_threshold=0.3`), requiring `3` hits to confirm and retaining lost tracks for `30` frames.
2. **Pose Estimation:** `PoseEstimator.estimate_pose()` crops each tracked worker (+10% margin) and runs `yolov8n-pose.pt` (`conf=0.25`), falling back to `_generate_geometric_keypoints()` if `< 5` keypoints exist.
3. **Behavioral Evaluation (`TemporalWorkerState.update()`):**
   - `FALL` (Level 3): 3.5s window; requires prior upright stance (or `len(history) <= 3`), horizontal posture, and rapid drop (`drop_speed > earliest.h * 0.25` or `height_ratio < 0.70`). Suppressed for `upper_body_only` close-ups with `torso_angle < 50°`.
   - `PROLONGED_LYING` (Level 2): `>= 3` horizontal snapshots within 4.0s.
   - `PROLONGED_IMMOBILITY` (Level 3 post-fall, Level 2 otherwise): `< 30px` drift over `IMMOBILITY_SECONDS` (10s).
   - `POSSIBLE_SLEEPING` (Level 2): `head_tilt > 20°` or `torso_angle > 28°` in `>= 60%` of samples over `SLEEPING_CONFIRMATION_SECONDS` (8s) with `< 30px` drift and wrist span `<= 45px`.
   - `ABNORMAL_POSTURE` (Level 2): `30° <= torso_angle <= 65°` and `aspect_ratio < 1.35` over `POSTURE_CONFIRMATION_SECONDS` (3s).
   - `CELL_PHONE_USE` (Level 2): Pose ear/texting wrist geometry (`>= 40%` of 3s window) OR COCO class 67 `cell_phone` overlap.

### C. Environmental Risk Detection (`icsi/fire_detector.py`)
1. `FireDetector.detect()` converts frame to HSV and checks two yellow/orange/red HSV ranges (`H: 0–25` and `26–45`) AND an RGB rule (`R > G > B`, `R > 170`, `G > 90`).
2. Masks out all tracked worker bboxes (`exclude_bboxes`) to prevent orange/red vests or skin from triggering fire.
3. Applies `5x5` morphological open + 2x dilate, keeps contours with `area >= 150` px and peak `V >= 220`, and emits `FLAME`.
4. **Smoke, welding sparks, steam, and dust** have **no detection or discrimination logic**.

---

## 5. Root Causes of False-Positive Detections

| Category | Root Cause & Exact Reference |
|---|---|
| **Helmet / Vest / Mask / Glasses (YOLO)** | Very low confidence thresholds (`0.15` for hardhat/vest/mask, `0.20` for glasses in `icsi/yolo_detector.py` L120–127) allow weak background false positives. |
| **Helmet (Class Mapping)** | `"head": "hardhat"` in `PPE_CLASS_MAP` (`icsi/yolo_detector.py` L30) maps bare heads directly to compliant hardhats. |
| **PPE (HSV Fallback)** | `PPE_HSV_PROFILES` (`icsi/ppe_analyzer.py` L18–65): white walls/ceilings match `hardhat` white (`v_min: 0.85`, 15% ratio); silver/navy clothing matches `vest` (7% ratio); beards/shadows/blue shirts match `mask` (5% ratio); dark hair/skin reflections match `glasses` (3% ratio). |
| **PPE (Frontend Dual Loop)** | `static/app.js` `runDetectionLoop()` (L419–981) runs client-side COCO-SSD + `analyzeZone()` HSV checks concurrently with `/api/detect-yolo`, creating duplicate/conflicting violation records. |
| **Fall Detection** | `TemporalWorkerState._evaluate_fall()` (`icsi/temporal_engine.py` L148): `if (was_upright or len(self.history) <= 3)` can fire a Level-3 `FALL` within frames 2–3 for someone entering the scene already bent or crouching. |
| **Immobility & Sleeping** | Fixed pixel drift `< 30.0` px (`icsi/temporal_engine.py` L207, L242) is not normalized to person bbox height or camera resolution — distant workers can move substantially in real-world meters while staying `< 30` px. |
| **Fire Detection** | `FireDetector.detect()` (`icsi/fire_detector.py` L81–125) lacks temporal persistence or flicker/motion analysis, so static orange/red lights, heaters, reflections, or welding arcs outside worker boxes trigger `FLAME`. |
| **Dashboard Counters** | `updateStats()` (`static/app.js` L1739–1758) mixes registered `workers.length` with `violationTodayCount`, and `stat-model-acc` displays a simulated formula (`70 + dlIterations * 0.5`). |

---

## 6. Root Causes of Missed Violations (False Negatives)

| Category | Root Cause & Exact Reference |
|---|---|
| **Mobile Phone Usage** | **1.** `ByteTracker` drops `has_cell_phone` in `Track.to_dict()` (`icsi/tracker.py` L209–239), so `IncidentEngine` L75 never sees YOLO phone detections. **2.** `YOLOFrameRequest.rules` (`icsi/api_gateway.py` L151–153) omits `"cell_phone"`, so `_detect_cell_phones()` never runs unless explicitly requested. |
| **Dark / Grey Hardhats** | `PPE_HSV_PROFILES["hardhat"]` (`icsi/ppe_analyzer.py` L33–34) explicitly excludes grey/black; `hardhat` HSV crop only checks top `0.0–0.12` of person bbox (`yolo_detector.py` L698). |
| **Sleeping Detection** | `TemporalWorkerState._evaluate_sleeping()` (`icsi/temporal_engine.py` L245–253) pools `left_wrist` and `right_wrist` coordinates together before taking `max - min`; a stationary worker whose hands rest `> 45` px apart is misclassified as "active hand movement", suppressing `POSSIBLE_SLEEPING`. |
| **Track Resets / Missed Temporal Events** | `ByteTracker` (`icsi/tracker.py` L353–397) uses single-stage IoU matching (`0.3` threshold) with no ReID or centroid fallback; brief occlusion drops the track ID and resets 8s sleeping / 10s immobility timers. |
| **Pose Keypoints in Crowds** | `PoseEstimator.estimate_pose()` (`icsi/pose_estimator.py` L91) always picks `kp_obj.data[0]` from the padded crop; if two workers overlap, it can extract the wrong worker's skeleton. |
| **Smoke / Steam / Sparks** | Smoke detection is **completely unimplemented** (`icsi/fire_detector.py`). |
| **Fire Occluded by Worker** | `FireDetector.detect()` (`icsi/fire_detector.py` L100–107) zeroes out all `exclude_bboxes`; a fire behind or directly in front of a worker's bbox is erased. |
| **AI Verification Frames Missing** | `icsi/narration_hooks.py` L84 calls `get_queue_worker().enqueue(inc)` **without passing `keyframes`**, so `ai_layer/verifier.py` receives an empty keyframe list during live detection. |

---

## 7. Risk-Rule Conflicts

1. **`FIRE_HAZARD` Severity Downgrade (`icsi/severity_engine.py` L18–53 vs `icsi/incident_engine.py` L164–178):**  
   `IncidentEngine` emits `event_type="FIRE_HAZARD"` and appends it to `active_emergencies`, but `"FIRE_HAZARD"` is absent from `SeverityEngine.EVENT_SEVERITY_MAP`, causing `SeverityEngine.classify()` to default it to **Level 1 (`VIOLATION`)**.
2. **Context Stripped in `SeverityEngine.format_incident()` (`icsi/severity_engine.py` L85):**  
   Calls `SeverityEngine.classify(event_type)` without passing `context`, bypassing `is_post_fall` and `critical_machinery` escalation rules (L56–59).
3. **Incompatible Severity Taxonomies Across Modules:**  
   - `SeverityEngine`: `VIOLATION` / `SAFETY_ALERT` / `EMERGENCY` (written to `EventStore` by `IncidentEngine` L206).  
   - `PredictiveRiskEngine` & `rules/dsl.py`: `LOW` / `MEDIUM` / `HIGH` / `CRITICAL`.  
   - `BaselineRiskEngine`: `SAFE` / `WARNING` / `DANGER`.  
   - `icsi/assistant/tools.py` L41 queries `EventStore` for `("HIGH", "CRITICAL")` — matching **zero** events written by `IncidentEngine`.
4. **Head-On Collision TTC Blind Spot (`icsi/baseline_risk_engine.py` L132–135):**  
   `cos_theta = max(0.0, dot(v_w, v_m) / (|v_w||v_m|))` becomes `0.0` when a worker and machine move directly **toward each other** (opposite velocity vectors), zeroing out `phi_temporal` (`cos_theta * exp(-ttc)`) in the worst-case head-on scenario.
5. **Unit & Threshold Mismatches:**  
   - `RuleEngine.evaluate_condition()` (`icsi/rules/engine.py` L37–39) compares pixel distances from `SceneGraphBuilder` against `Relation.value` (defined in meters in `icsi/rules/dsl.py` L8).  
   - `SceneGraphBuilder` uses `150.0` px proximity vs `BaselineRiskEngine` `200.0` px `d_critical`.
6. **`PredictiveRiskEngine.check_zone_burst()` Double Mutation (`icsi/predictive_risk_engine.py` L130–181 & `api_gateway.py` L315):**  
   `score_worker()` calls `check_zone_burst()` for every worker, mutating `_zone_baseline` and setting cooldown before `api_gateway.py` L315 checks `check_zone_burst()` for WebSocket broadcast.
7. **Frontend Violation Double-Counting (`icsi/api_gateway.py` L329–332):**  
   `total_viol = len(routine_violations) + sum(1 for w in scored_workers if not w.get("compliant", True))` double-counts non-compliant workers.
8. **Configuration Ignored:**  
   `icsi/config.py` defines `CONFIDENCE_THRESHOLD`, `IOU_THRESHOLD`, `FALL_CONFIRMATION_SECONDS`, `ENABLE_CLAHE`, etc., but `YOLODetector` and `TemporalEngine` largely use hardcoded constants instead.

---

## 8. Performance Bottlenecks

1. **Per-Worker Pose Inference (`icsi/pose_estimator.py` L87):** Runs `yolov8n-pose.pt` once *per detected worker* per frame instead of once on the full frame (unlike `icsi/condition/pose.py` L48).
2. **Synchronous RAG in Hot Frame Loop (`icsi/api_gateway.py` L275–284):** `api_detect_yolo()` runs `rag_engine.query_compliance()` (MiniLM embedding + FAISS) synchronously on the request thread for every non-compliant worker on every frame.
3. **Secondary Full-Frame YOLO Inference (`icsi/yolo_detector.py` L428–462):** `_detect_cell_phones()` runs a second full `yolov8n.pt` inference whenever `rules.get("cell_phone")` is enabled.
4. **Pure-Python Pixel HSV Loops:** Both `icsi/ppe_analyzer.py` (`analyze_zone_pixels`, L109–116) and `static/app.js` (`analyzeZone`) iterate pixels in Python/JS instead of vectorized `cv2.inRange` / NumPy masks.
5. **Dual Client + Server Inference (`static/app.js` L419–981):** Browser runs TF.js COCO-SSD + MoveNet on every animation frame *while simultaneously* posting frames to `/api/detect-yolo`.
6. **Blocking I/O in Async Route (`icsi/groq_service.py` L488, L527):** `async def chat_stream` calls blocking `requests.post(..., timeout=20)` directly on FastAPI's asyncio event loop.
7. **20–30s Cold Startup:** `MultimodalRAGCompliance` initializes `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) at module import time in `api_gateway.py`.

---

## 9. Security, Dependency & Environment Audit

### Security Issues
1. **No Authentication on Core & Destructive Endpoints (`icsi/api_gateway.py`):** `DELETE /api/violations`, `DELETE /api/violations/{id}`, `POST /api/tracker/reset`, `/api/emergencies/{id}/dismiss`, and assistant tool `reset_tracker` (`icsi/assistant/tools.py` L28–32) have zero auth. Only `narration_routes.py` checks `X-Admin-Token`.
2. **SSRF Risk (`icsi/api_gateway.py` L501–521):** `GET /api/proxy-stream?url=...` fetches arbitrary user-supplied URLs via `requests.get(url)` without allowlisting or blocking private IPs.
3. **Path Traversal (`icsi/api_gateway.py` L718–739 & `icsi/investigator/router.py` L54):** `POST /api/process_video` checks arbitrary `os.path.exists(path)` and writes `file.filename` without `os.path.basename` sanitization; `investigator/router.py` uses `.startswith()` instead of `os.path.commonpath()`.
4. **Permissive CORS (`icsi/api_gateway.py` L61–67):** `allow_origins=["*"]` combined with `allow_credentials=True`.
5. **LLM-Generated Python Code Endpoint (`icsi/api_gateway.py` L749–756):** `/api/v1/rules/compile` returns raw LLM-generated Python code (`icsi/condition/rule_compiler.py`).
6. **Hardcoded Fallback Admin Token (`static/admin_incidents.js` L10):** Note: `admin_incidents.js` is currently unlinked from `static/index.html`, but the file still contains a default client-side fallback token.

### Dependency Inventory & Issues
- **`requirements.txt` Corruption:** Contains mixed UTF-8 and UTF-16LE bytes (`r e p o r t l a b = = 5 . 0 . 1` with null bytes), which can break `pip install -r requirements.txt` on strict parsers.
- **Missing from `requirements.txt`:** `python-dotenv` (imported in `icsi/config.py`), `sqlalchemy` (used in `icsi/events/store.py` & `icsi/investigation/store.py`), `torch` / `torchvision` (implicit via `ultralytics` / `sentence-transformers`), `websockets` (implicit via FastAPI WS).
- **Declared in `requirements.txt`:** `fastapi>=0.100.0`, `uvicorn>=0.22.0`, `pydantic>=2.0`, `langchain>=0.1.0`, `langchain-community>=0.0.10` (deprecated warning), `sentence-transformers>=2.2.2`, `faiss-cpu>=1.7.4`, `numpy>=1.24.0`, `networkx>=3.0`, `pydantic-settings>=2.0.0`, `requests>=2.31.0`, `python-multipart>=0.0.6`, `ultralytics>=8.0.0`, `opencv-python>=4.8.0`, `scipy>=1.10.0`, `pillow>=10.0.0`, `reportlab==5.0.1`, `groq==0.4.2`, `wandb>=0.15.0`, `pyyaml>=6.0`.
- **Dev (`requirements-dev.txt`):** `ruff`, `pytest`, `fastapi`, `httpx`.
- **Causal (`requirements-causal.txt`):** 54 pinned packages including `dowhy==0.14`, `causal-learn==0.1.4.8`, `scikit-learn==1.9.1`, `pandas==3.0.6`, `statsmodels==0.15.0`, `cvxpy==1.9.3`.
- **Deprecated APIs:** `langchain_community` sunset warning; `HuggingFaceEmbeddings` deprecation; Pydantic v1 `class Config` & `.schema()` in `icsi/rules/dsl.py` and `compiler.py`.

### Required Environment Variables
| Variable | Purpose | Default / Required |
|---|---|---|
| `GROQ_API_KEY` | Groq LLM, Whisper, TTS, and Vision API calls | Optional (falls back to offline templates) |
| `ADMIN_TOKEN` | `X-Admin-Token` secret for `narration_routes.py` | Unset -> admin endpoints return `403` |
| `ICSI_NARRATION_ENABLED` | Enables narration, activity labels, feedback hooks | `"false"` |
| `ICSI_AI_LAYER_ENABLED` | Enables background AI verification queue | `"false"` |
| `ICSI_AI_PROVIDER` | AI verifier backend (`none`, `groq`, `ollama`) | `"none"` |
| `ICSI_GROQ_MODEL` | Groq vision model name | `"llama-3.2-11b-vision-preview"` |
| `ICSI_OLLAMA_HOST` | Local Ollama server URL | `"http://localhost:11434"` |
| `ICSI_OLLAMA_MODEL` | Local Ollama vision model | `"llama3.2-vision"` |
| `ICSI_AI_DAILY_CAP` | Max daily AI verification calls | `"200"` |
| `MODEL_PATH` / `MODEL_TYPE` / `POSE_MODEL_PATH` / `POSE_MODEL_TYPE` / `TRACKER_TYPE` | Model selection overrides in `icsi/config.py` | `yolov8n.pt`, `yolov8`, `yolov8n-pose.pt`, `ultralytics_pose`, `bytetrack` |
| `MIN_DETECTION_CONFIDENCE`, `CONFIDENCE_THRESHOLD`, `IOU_THRESHOLD`, `PERSON_CONFIDENCE_THRESHOLD` | Detection thresholds in `icsi/config.py` | `0.35`, `0.35`, `0.45`, `0.35` |
| `FALL_CONFIRMATION_SECONDS`, `IMMOBILITY_SECONDS`, `SLEEPING_CONFIRMATION_SECONDS`, `POSTURE_CONFIRMATION_SECONDS` | Temporal behavior windows | `1.5`, `10.0`, `8.0`, `3.0` |
| `ALERT_COOLDOWN`, `REPEATED_EVENT_WINDOW` | Deduplication windows | `15.0`, `30.0` |
| `ENABLE_VLM`, `ENABLE_NOTIFICATIONS`, `ENABLE_CLAHE`, `CLAHE_CLIP` | Pipeline toggles | `true`, `false`, `true`, `2.0` |

---

## 10. Complete List of FastAPI Endpoints

- **Core Gateway (`icsi/api_gateway.py`):** `WS /ws/events`, `GET /`, `GET /favicon.ico`, `GET /health`, `POST /api/analyze-ppe`, `POST /api/detect-yolo`, `POST /api/tracker/reset`, `GET /api/violations`, `GET /api/violations/stats`, `POST /api/violations`, `GET /api/violations/{violation_id}`, `PATCH /api/violations/{violation_id}`, `DELETE /api/violations/{violation_id}`, `DELETE /api/violations`, `POST /api/violations/{violation_id}/remediate`, `POST /api/sentinel/vision`, `POST /api/vision/analyze_worker`, `POST /api/sentinel/voice`, `POST /api/violation-alert`, `POST /api/detection-pattern`, `POST /api/compliance-briefing`, `GET /api/proxy-stream`, `GET /api/emergencies`, `POST /api/emergencies/{incident_id}/acknowledge`, `POST /api/emergencies/{incident_id}/dismiss`, `POST /api/emergencies/{incident_id}/investigate`, `POST /api/audio-distress`, `GET /api/emergency-alerts`, `PATCH /api/emergency-alerts/{alert_id}`, `POST /api/tts`, `POST /process-frame`, `POST /groq-ai`, `POST /query-regulation`, `GET /api/features`, `POST /api/process_video`, `POST /api/v1/rules/compile`, `GET /api/risk-scores`, `GET /api/alerts/grouped`, `GET /api/burst-status`, `GET /api/ws-clients`, `GET /api/config`.
- **Narration & AI Layer (`icsi/narration_routes.py`):** `GET /api/incidents/{incident_id}/narration`, `POST /api/incidents/{incident_id}/feedback` (Admin), `GET /api/incidents/review` (Admin), `GET /api/ai-layer/metrics` (Admin).
- **Events (`icsi/events/router.py`, gated 503):** `POST /api/v1/events/video`, `POST /api/v1/events/ingest-frame`, `POST /api/v1/events/event`, `GET /api/v1/events/events`, `GET /api/v1/events/events/{event_id}`, `GET /api/v1/events/scene`, `POST /api/v1/events/ttc`, `POST /api/v1/events/pet`, `POST /api/v1/events/evidence/{event_id}`, `GET /api/v1/events/chain/verify`.
- **Investigation (`icsi/investigation/router.py`, gated 503):** `POST /api/investigation/start`, `GET /api/investigation/status/{job_id}`, `GET /api/investigation/report/{job_id}/pdf`.
- **Assistant, Investigator & Rules:** `POST /api/v1/assistant/chat`, `POST /api/v1/investigator/investigate`, `GET /api/v1/investigator/clip`, `POST /api/rules/compile`, `POST /api/rules/backtest`, `POST /api/rules/activate`, `GET /api/rules`.

---

## 11. Existing Test Execution Results & Coverage Audit

### Observed Test Execution Results (Run on `main`, 2026-11-29)
1. **Fast Unit & API Suite** (`.venv\Scripts\python -m pytest --ignore=tests/integration --ignore=tests/test_fallen_worker_collapse.py -q`):
   - **Result:** `1 failed, 139 passed, 2 skipped, 7 warnings in 222.94s (0:03:42)`
   - **Failure:** `tests/test_narration_phase1.py::test_flags_off_no_extra_fields` — `AssertionError` because `.env` sets `ICSI_AI_LAYER_ENABLED=true` (loaded by `icsi/config.py`), while the test only monkeypatches `ICSI_NARRATION_ENABLED="false"`.
2. **Full Suite** (`.venv\Scripts\python -m pytest -v`):
   - **Result:** Timed out / hung (`> 4m26s` with no progress) inside `tests/test_fallen_worker_collapse.py::test_fallen_worker_slow_collapse` (CPU YOLO+Pose inference at `max_fps=25.0` on `tests/data/fallen worker.mp4`).
3. **Collection via bare `pytest` (without `python -m`):**
   - **Result:** Collection error on `tests/integration/test_verifier.py` (`ModuleNotFoundError: No module named 'icsi'`), as it is a standalone script rather than a pytest module.

### Recommended Tests by Detection Category
- **PPE Detection:** Multi-frame temporal smoothing tests; false-positive stress tests (white walls, blue shirts, bare heads, dark hair); dark/grey hardhat recall; worker-to-PPE overlap boundary tests.
- **Behavioral Detection:** Post-fix `ByteTracker` -> `IncidentEngine` propagation of `has_cell_phone`; wrist-span independence test (`left_wrist` vs `right_wrist` separately when seated); initial-frame (`history <= 3`) crouching/bending non-fall test; normalized (bbox-height-relative) immobility drift across near/far camera scales.
- **Environmental Risk:** Flame vs static orange light/vest/welding-spark flicker tests; real smoke/dust test fixtures once smoke detection is implemented.
- **Risk & Severity:** `FIRE_HAZARD` -> Level 3 assertion; head-on collision (`cos_theta < 0`) TTC risk test; `SeverityEngine` taxonomy alignment across `IncidentEngine`, `PredictiveRiskEngine`, and `assistant/tools.py`.
- **Frontend / Backend / Security:** WebSocket `/ws/events` integration test; `/api/violations` CRUD tests; SSRF / path-traversal negative tests on `/api/proxy-stream` and `/api/process_video`; Playwright E2E test verifying `static/app.js` does not double-fire COCO-SSD + YOLO violations and handles `/api/v1/events/events` response schema (`{events: [...]}`).

---

## 12. Prioritized Improvement Roadmap

### P0 — Critical Correctness & Security (Fix Immediately)
1. **Fix `requirements.txt` encoding** (rewrite as clean UTF-8, add `python-dotenv`, `sqlalchemy`) and **remove hardcoded/unsafe endpoints**: add auth or disable destructive routes (`DELETE /api/violations`, `/api/tracker/reset`), validate/block private IPs on `/api/proxy-stream` (SSRF), sanitize filenames in `/api/process_video`, and restrict CORS origins.
2. **Fix `FIRE_HAZARD` severity** in `icsi/severity_engine.py` (`EVENT_SEVERITY_MAP["FIRE_HAZARD"] = (3, "EMERGENCY")`) and forward `context` in `SeverityEngine.format_incident()`.
3. **Fix `has_cell_phone` propagation** in `ByteTracker.Track.to_dict()` (`icsi/tracker.py`) and add `"cell_phone"` to `YOLOFrameRequest.rules` (`icsi/api_gateway.py`).
4. **Fix `"head": "hardhat"` mapping** in `icsi/yolo_detector.py` L30 and remove `or len(self.history) <= 3` false-fall trigger in `icsi/temporal_engine.py` L148.
5. **Fix `_evaluate_sleeping` wrist-span bug** (`icsi/temporal_engine.py` L245–253) by computing left and right wrist movement spans independently.

### P1 — High-Impact Accuracy & Performance
6. **Eliminate Per-Worker Pose Bottleneck:** Run `yolov8n-pose.pt` once on the full frame (matching `icsi/condition/pose.py`) instead of cropping and inferring once per worker in `icsi/pose_estimator.py`.
7. **Stop Synchronous RAG in `/api/detect-yolo`:** Cache OSHA/ISO compliance lookups by violation key (`NO-Hardhat`, `NO-Vest`, etc.) or move RAG enrichment async/lazy so frame inference stays real-time.
8. **Stop Dual Inference in `static/app.js`:** Skip browser TF.js COCO-SSD & MoveNet when `shouldUseYolo()` is active, and connect the frontend to `/ws/events` instead of 3s HTTP polling.
9. **Add Multi-Frame PPE Temporal Smoothing:** Require `>= 2` of last `3` frames (or `compliance_score` hysteresis) before emitting `PPE_VIOLATION`, and replace pure-Python HSV loops with vectorized NumPy/OpenCV.
10. **Normalize Drift Thresholds:** Express immobility/sleeping drift (`< 30px`) as a fraction of person bbox height (`0.15 * h`) instead of raw pixels.

### P2 — Medium-Term Architecture & Feature Completion
11. **Consolidate Dual Pipelines:** Unify `PoseEstimator` + `TemporalEngine` with `condition/pose.py` + `condition/state_machine.py`, and unify `AlertCooldownManager` + `SmartAlertGrouper`.
12. **Fix `BaselineRiskEngine` Head-On TTC:** Replace `cos_theta = max(0.0, dot(v_w, v_m))` with relative approach velocity toward the worker/machine centroid.
13. **Align Severity Taxonomies:** Standardize severity labels across `IncidentEngine`, `PredictiveRiskEngine`, and `assistant/tools.py`.
14. **Implement Real Smoke & Spark Filtering** (temporal flicker + motion/color-ratio or trained YOLO fire/smoke class) or remove smoke claims from docs/UI.
15. **Wire `keyframes` into `narration_hooks.py`** so `ai_layer/verifier.py` receives real crops, and fix `loadDatabaseViolations()` schema parsing in `static/app.js`.

### P3 — Strategic / Cleanup
16. **Resolve Prototype / Dead Code:** Either wire or archive `icsi/gnn_risk_predictor.py`, `icsi/causal/dataset_builder.py`, `icsi/vlm_investigator.py`, `api_gateway.py:run_video()`, and unused `icsi/rules/` backtester mocks.
17. **Fix `test_flags_off_no_extra_fields`** to isolate `ICSI_AI_LAYER_ENABLED` via `monkeypatch.delenv`, and mark `test_fallen_worker_slow_collapse` with `@pytest.mark.slow`.

