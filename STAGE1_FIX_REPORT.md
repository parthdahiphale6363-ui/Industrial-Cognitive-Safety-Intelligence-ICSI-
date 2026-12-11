# Stage 1: Critical Correctness Fixes — Implementation Report

**Branch:** `fix/icsi-critical-detection`  
**Base Audit:** [ICSI_TECHNICAL_AUDIT.md](file:///c:/Users/Asus/OneDrive/Desktop/Parth%20Portfolio/EDI/ICSI_TECHNICAL_AUDIT.md)

---

## 1. Modified Source Files & Explanations

1. **`icsi/yolo_detector.py`**
   - Removed `"head": "hardhat"` from `PPE_CLASS_MAP` so bare detected heads are never treated as compliant helmets.
   - Verified all remaining PPE class mappings (`hardhat`, `vest`, `mask`, `glasses`, and their `no_*` negative classes).
2. **`icsi/tracker.py`**
   - Preserved `has_cell_phone` on `Track.__init__`, `Track.update`, and `Track.to_dict()` so YOLO cell-phone detections survive tracking and reach `IncidentEngine`.
3. **`icsi/api_gateway.py`**
   - Added `"cell_phone": True` to default `YOLOFrameRequest.rules` (and `AnalyzePPERequest.rules` default) so `/api/detect-yolo` runs `_detect_cell_phones()` by default unless explicitly disabled.
4. **`icsi/temporal_engine.py`**
   - Removed `or len(self.history) <= 3` from `_evaluate_fall()` so workers entering the frame already bending, kneeling, or crouching are not falsely flagged as `FALL`; preserved rapid-fall transition detection and `upper_body_only` close-up protection.
   - Fixed `_evaluate_sleeping()` wrist-span calculation to measure `left_wrist` and `right_wrist` movement spans independently, preventing stationary hands resting `> 45` px apart from suppressing `POSSIBLE_SLEEPING`.
5. **`icsi/severity_engine.py`**
   - Mapped `"FIRE_HAZARD": 3`, `"FLAME": 3`, and `"SMOKE": 3` to Level 3 `EMERGENCY` in `EVENT_SEVERITY_MAP`.
   - Added optional `context` parameter to `SeverityEngine.format_incident()` and forwarded it to `SeverityEngine.classify(event_type, context=context)`.
6. **`icsi/incident_engine.py`**
   - Passed `context={"is_post_fall": severity_level == 3 or b_event.get("severity") == "EMERGENCY"}` into `SeverityEngine.format_incident()` so contextual escalation works end-to-end.

---

## 2. Regression Tests Added & Fixed

- **`tests/test_behavior_engine.py`**
  - `test_entering_frame_crouching_or_bending_not_fall`
  - `test_sleeping_stationary_hands_apart_not_suppressed`
  - `test_sitting_reading_looking_down_with_active_hands_not_sleeping`
- **`tests/test_cell_phone_and_severity.py`**
  - `test_bare_head_not_mapped_to_hardhat`
  - `test_cell_phone_propagation_tracker_to_incident`
  - `test_fire_hazard_severity_is_level_3_emergency`
- **`tests/test_narration_phase1.py`**
  - Fixed `test_flags_off_no_extra_fields` test isolation by also setting `ICSI_AI_LAYER_ENABLED="false"` via `monkeypatch.setenv` (since `icsi/config.py` loads `.env` on import), without weakening any assertions.

---

## 3. Test Execution Report

Command run on branch `fix/icsi-critical-detection`:
```powershell
.venv\Scripts\python -m pytest tests/test_behavior_engine.py tests/test_cell_phone_and_severity.py tests/test_person_count.py tests/test_tiebreak.py tests/test_risk_scenes_api.py tests/test_yolo_api_endpoint.py tests/test_narration_phase1.py tests/test_ai_layer_phase2.py tests/test_startup_configs.py -v
```
**Observed Result:** `54 passed, 7 warnings in 27.97s` (0 failures, 0 skipped).

---

## 4. Remaining Unresolved Issues (Deferred to Stage 2+)

1. **Performance:** `PoseEstimator.estimate_pose()` still runs per-worker pose inference; `api_detect_yolo()` runs synchronous RAG queries; `static/app.js` runs TF.js COCO-SSD + MoveNet concurrently with `/api/detect-yolo`.
2. **Environmental Detection:** `FireDetector` has no smoke, spark, or steam/dust discrimination.
3. **PPE Smoothing & HSV Fallbacks:** No multi-frame PPE hysteresis in `/api/detect-yolo`; HSV fallback profiles still cause false positives on white walls/dark hair and miss dark/grey hardhats.
4. **Security & Dependencies:** Destructive/control endpoints in `api_gateway.py` remain unauthenticated; `/api/proxy-stream` lacks SSRF validation; `requirements.txt` has mixed UTF-8/UTF-16LE encoding and missing entries (`python-dotenv`, `sqlalchemy`).
5. **Architecture & Risk Conflicts:** `BaselineRiskEngine` head-on collision `cos_theta` bug, `PredictiveRiskEngine` `check_zone_burst()` double mutation, incompatible severity taxonomies (`assistant/tools.py` vs `IncidentEngine`), `static/app.js` `loadDatabaseViolations()` schema mismatch, and WebSocket `/ws/events` unused by frontend.

