# ICSI Narration + AI Layer Specification

The **Narration + AI Layer** is an additive governance, human feedback, and automated verification subsystem for the Industrial Cognitive Safety Intelligence (ICSI) platform.

---

## 1. Feature Flags & Activation

Both flags default to `false` ensuring zero runtime overhead, no additional imports at boot, and complete backwards compatibility.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `ICSI_NARRATION_ENABLED` | `false` | Enables template-based incident narration, worker activity labeling, and human feedback endpoints. |
| `ICSI_AI_LAYER_ENABLED` | `false` | Enables background vision AI verification, circuit breaking, face blurring, and metrics. |

---

## 2. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ADMIN_TOKEN` | *None* | Shared secret required in `X-Admin-Token` header for feedback, review, and metrics endpoints. If unset, admin endpoints return HTTP 403. |
| `ICSI_AI_PROVIDER` | `none` | Vision verification provider (`none`, `groq`, `ollama`). |
| `GROQ_API_KEY` | *None* | API key for Groq vision API (used when `ICSI_AI_PROVIDER=groq`). |
| `ICSI_GROQ_VISION_MODEL` | *(empty)* | Vision-capable Groq model id (`ICSI_GROQ_MODEL` is still read as a fallback). Groq retired `llama-3.2-11b-vision-preview`; set this to a vision model your account lists. |
| `ICSI_OLLAMA_HOST` | `http://localhost:11434` | Base URL for local Ollama HTTP API. |
| `ICSI_OLLAMA_MODEL` | `llama3.2-vision` | Model name for local Ollama vision queries. |
| `ICSI_AI_DAILY_CAP` | `200` | Maximum number of AI verification calls allowed per 24-hour UTC window. |

---

## 3. API Endpoints

### Public Endpoints
* **`GET /api/incidents/{incident_id}/narration`**:
  Returns factual, template-generated sentence constructed solely from measured sensor and detection values.
  ```json
  {
    "incident_id": "INC-17000000-W-003-FALL",
    "text": "14:32:10, Zone B, W-003, possible fall detected. Torso angle: 65.2° (horizontal); Level 3; Reference: OSHA 1910.132.",
    "facts": {
      "worker_id": "W-003",
      "zone": "Zone B",
      "torso_angle_deg": 65.2,
      "severity_level": 3
    }
  }
  ```

### Admin Endpoints (Require `X-Admin-Token` Header)
* **`POST /api/incidents/{incident_id}/feedback`**:
  Submit human ground truth (`confirmed` or `false_alarm`). Stored in `data/feedback.db`.
  ```json
  // Request
  {"label": "confirmed", "zone": "Zone B"}
  // Response
  {"status": "SUCCESS", "incident_id": "INC-17000000-W-003-FALL", "label": "confirmed", "id": 1}
  ```
* **`GET /api/incidents/review`**:
  Retrieves incidents routed to the review queue (flagged as false alarms or rejected Level 1-2 alerts).
* **`GET /api/ai-layer/metrics`**:
  Returns precision, recall, F1 score, confusion matrix, and false-alarm reduction percentage computed against human admin feedback.

---

## 4. Privacy & Edge Anonymization

Before sending visual frames to any external cloud provider (e.g., Groq):
1. **Bounding-Box Cropping**: The frame is tightly cropped around the worker's bounding box. Surrounding site context, bystanders, and proprietary machinery outside the bounding box are not transmitted.
2. **Face Blurring**: An on-device OpenCV Haar frontal face cascade locates human faces within the crop and applies a heavy Gaussian blur (`kernel=(51,51)`). If the face cascade is unavailable, the top 25% of the person crop is blurred automatically.
3. **Hard Failure Guard**: If frame decoding or face blurring fails, **the frame is blocked from transmission** and the verifier returns `verdict: "uncertain"` with reason `"Privacy face-blurring check failed"`.

---

## 5. Architectural Invariants & Safety Guardrails

1. **Level 3 Emergency Protection**:
   Emergencies (`FALL`, `COLLAPSE`, `DISTRESS_CALL`, `UNRESPONSIVE_WORKER`) **can NEVER be suppressed, rejected, or downgraded** by any AI model. If an AI provider returns `verdict: "rejected"` for a Level 3 incident, the guardrail automatically vetoes the rejection and forces `verdict: "uncertain"`. AI output serves solely as human annotation.
2. **No Hallucinated Facts**:
   Narration sentences are synthesized using strict declarative templates populated only with measured telemetry fields.
3. **Non-Blocking Background Execution**:
   Model inference runs inside an asynchronous background queue worker (`icsi/ai_layer/queue_worker.py`). Real-time detection, ByteTrack tracking, alarm dispatch, and WebSocket streaming never block on an LLM call.
4. **Circuit Breaking**:
   If an AI provider fails 5 consecutive times (network failure, rate limit, timeout), the circuit breaker opens for 60 seconds, preventing outbound request pileups.

---

## 6. Known Limitations & Non-Medical Disclaimer

* **Activity Labels are Hints**:
  Labels (`standing`, `walking`, `bending`, `crouching`, `lying`, `still`, `unknown`) are geometric heuristics based on 17-point keypoint angles and motion relative to bounding box height. They are observational hints, not medical diagnoses.
* **AI Vision Can Err**:
  Vision language models can misinterpret complex occlusions, dirty lenses, or reflections. AI descriptions are clearly labeled in the user interface as *"AI description (may contain errors)"*.
* **Not a Certified Safety Device**:
  ICSI is a supervisory monitoring and situational awareness tool. It does not replace physical site safety protocols or human safety officers.

---

## 7. Rollback Procedure

If this feature needs to be disabled:
1. **Immediate Zero-Downtime Rollback**:
   Set environment variables in production:
   ```bash
   ICSI_NARRATION_ENABLED=false
   ICSI_AI_LAYER_ENABLED=false
   ```
   Restart the backend. All narration, activity labeling, and AI layer hooks become inert.
2. **Git Rollback**:
   Revert the feature branch commits:
   ```bash
   git revert 31823f7 3960410
   ```

