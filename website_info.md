# Industrial Cognitive Safety Intelligence (ICSI) - Comprehensive Platform & Website Documentation

## 1. Executive Summary & Platform Overview

The **Industrial Cognitive Safety Intelligence (ICSI)** platform is an enterprise-grade AI-powered industrial safety system designed for real-time Personal Protective Equipment (PPE) compliance monitoring, dynamic hazard detection, spatial risk assessment, and emergency distress triage. 

Unlike traditional static computer vision systems that rely solely on basic bounding-box object detection, ICSI integrates:
1. **Spatio-Temporal Scene Graph Reasoning**: Models relational interactions between workers, heavy machinery, hazardous equipment, and restricted industrial zones over time.
2. **Multimodal Physics & Spatial Risk Engine**: Computes real-time Euclidean distances, Time-To-Collision (TTC) trajectory vectors, and spatial zone violations.
3. **Multimodal Retrieval-Augmented Generation (RAG)**: Connects live detection data with an offline FAISS vector store containing OSHA (Occupational Safety and Health Administration) and ISO 45001 regulatory standards.
4. **Groq Cloud LLM Integration**: Generates real-time natural language shift briefings, pattern analysis, OSHA violation remediation advice, audio distress classification, and Text-to-Speech (TTS) audio emergency broadcasts.
5. **Real-Time Voice Emergency Triage**: Captures worker audio via Web Audio API, applies Levenshtein fuzzy keyword filtering, and triages alerts into a prioritized emergency dispatch heap.

---

## 2. Complete Technology Stack

### Frontend Stack
* **Language & Syntax**: Modern JavaScript (ES6+ Standard), HTML5 Semantic Elements.
* **Styling & Theme**: Vanilla CSS3 with CSS Custom Properties (Variables), Responsive Flexbox & Grid layouts, Glassmorphism (`backdrop-filter: blur()`), Cyberpunk Dark Aesthetic, dynamic neon accents (`Cyan #00f3ff`, `Amber #ff9d00`, `Neon Red #ff0256`, `Emerald #00ff66`).
* **Computer Vision Inference (In-Browser)**: TensorFlow.js (`@tensorflow/tfjs`) paired with COCO-SSD / MobileNet object detection models for client-side fallback inference.
* **Audio & Signal Processing**: Web Audio API with Audio Worklet Processor (`audio-processor.js`) for micro-distress detection and real-time audio buffer capture.
* **Canvas & Graphics**: HTML5 2D Canvas API for live spatio-temporal spatial heatmaps, interactive danger zone polygon drawing, and dynamic video bounding box overlays.
* **Typography**: Google Fonts (`Inter`, `JetBrains Mono`, `Orbitron`).

### Backend Stack
* **Web Gateway**: Python 3.10+, FastAPI framework, Uvicorn ASGI Server, CORS Middleware.
* **Data Validation & Serializers**: Pydantic v2 `BaseModel` schemas.
* **Graph Neural Network & Scene Graph Engine**: Python `NetworkX` graph structures and custom node/edge relational builders (`scene_graph_builder.py`).
* **Physics & Risk Assessment**: Custom vector geometry calculations for Euclidean distance and Time-To-Collision (TTC) dynamic metrics (`baseline_risk_engine.py`).
* **Vector Search & Embeddings**: FAISS (`faiss-cpu`), Sentence-Transformers (`all-MiniLM-L6-v2`) for OSHA/ISO semantic text search (`multimodal_rag_compliance.py`).
* **Image Processing & HSV Profiling**: OpenCV (`cv2`) / PIL (Pillow) image manipulation, HSV color space conversion, and adaptive pixel density analysis (`ppe_analyzer.py`).
* **LLM & AI Services**: Groq Cloud REST API (`Llama 3`, `Mixtral`), Groq Whisper-large-v3 model for speech-to-text audio transcription, local Text-to-Speech synthesis (`groq_service.py`).
* **Data Persistence**: JSON storage repository (`data/violations.json`) with safe atomic write transactions and query filtering (`violation_store.py`).
* **Alert Triage System**: Python `asyncio` locks, `heapq` priority min-heap queue, Levenshtein fuzzy distance matching (`alert_triage.py`).

---

## 3. Directory & File Architecture

```
c:/Users/Asus/Desktop/EDI/
├── icsi/                             # Backend Python Core Package
│   ├── __init__.py                   # Package initialization
│   ├── api_gateway.py                # FastAPI server REST & Streaming gateway
│   ├── alert_triage.py               # Fuzzy distress keyword matcher & Priority Heap queue
│   ├── baseline_risk_engine.py       # Physics, Euclidean distance, and TTC vector calculations
│   ├── config.json                   # System parameters & distress keywords configuration
│   ├── digital_twin_simulator.py     # 3D spatial digital twin physics interface stub
│   ├── gnn_risk_predictor.py         # Graph Neural Network risk forecasting stub
│   ├── groq_service.py               # Groq LLM, Whisper STT, TTS, and Vision integrations
│   ├── multimodal_rag_compliance.py  # Local FAISS vector store & Sentence Transformer retriever
│   ├── ppe_analyzer.py               # Multi-signal HSV color profiling & temporal smoothing PPE engine
│   ├── scene_graph_builder.py        # Spatio-temporal relational scene graph builder
│   ├── test_distress_pipeline.py     # Pipeline integration test script
│   └── violation_store.py            # Local JSON database storage layer for safety infractions
├── static/                           # Web Application Frontend Assets
│   ├── index.html                    # Single Page Application (SPA) HTML layout
│   ├── style.css                     # Main stylesheet (Cyberpunk design system, animations, grid)
│   ├── app.js                        # Master frontend application logic & camera/TF.js controller
│   ├── audio-processor.js            # Web Audio API worklet for live voice distress analysis
│   └── data-privacy.html             # Data protection and privacy policy page
├── data/                             # Data Storage Directory
│   └── violations.json               # Persisted safety violation logs
├── scratch/                          # Temporary Development & Experimentation Scripts
│   └── test_vision.py                # Vision API testing script
├── run_demo.py                       # Executable CLI pipeline demo script
├── run_all.bat                       # Batch file script for starting the platform
├── extract.py                        # Utility script for extracting page elements
├── fix_html_clean.py                 # HTML cleaning and formatting utility
├── fix_js_clean.py                   # JS cleaning utility
├── fix_js_final.py                   # JS final build utility
├── fix_js_perfect.py                 # JS perfection patch script
├── fix_js_real.py                    # JS patch script
├── fix_ui.py                         # UI layout patch script
├── fix_ui2.py                        # UI styling patch script
├── sentinel_html.txt                 # Clean HTML code backup
├── sentinel_html_clean.txt           # Minified HTML reference
├── sentinel_js.txt                   # Javascript code reference
├── sentinel_js_clean.txt             # Minified JS reference
├── sentinel_js_perfect.txt           # Verified JS reference
├── requirements.txt                  # Python package dependencies manifest
├── research_proposal.md              # Academic research paper & system design architecture
└── website_info.md                   # Complete platform and website documentation (this file)
```

---

## 4. Detailed Frontend Interface & Features

The ICSI frontend is designed as an interactive, highly responsive Single Page Application (SPA) divided into six functional navigation sections:

### 4.1 Navigation & Global Controls
* **Header Bar**: Displays the ICSI platform branding, quick stats indicators, global camera switcher, system time display, backend health status badge, and theme toggles.
* **Sidebar Menu**:
  * **Tab Switchers**: Dashboard, Live Detection, CCTV Monitor, Safety RAG, Emergency Alerts, Data Privacy.
  * **"Zero Accidents" Counter**: Tracks continuous days without a safety incident.
  * **System Heartbeat Widget**: Displays live ping latency and backend API connection health.
  * **Auxiliary Links**: Dynamic stubs for Advanced Analytics, Worker Fatigue AI, Voice Emergency AI, and Drone Aerial Monitoring.

### 4.2 Dashboard (Main Landing View)
* **Top Metric Counter Cards**:
  1. *Active Workers*: Real-time count of detected personnel across all camera feeds.
  2. *Daily Violations*: Total infractions recorded during the current shift.
  3. *PPE Compliance %*: Overall workplace compliance rate with color-coded status indicator.
  4. *Active Cameras*: Total active video feeds monitored by the gateway.
  5. *AI Risk Index*: Dynamic site risk score (LOW, MEDIUM, HIGH, CRITICAL).
  6. *ST-GCN Accuracy*: Accuracy metric for the spatio-temporal graph neural network model.
* **Spatial AI Heatmap Canvas**: Interactive HTML5 Canvas rendering real-time worker movement heatmaps categorized into:
  * *Safe Zone* (Green tint grid)
  * *Caution Zone* (Yellow tint buffer)
  * *Danger Zone* (Red glow overlay)
  * *Trajectory Trails*: Visualizes historical motion vectors for active workers.
* **Recent Violations Panel**: Real-time activity feed listing recent infractions with status badges, worker IDs, camera location tags, missing PPE labels, and remediation trigger buttons.
* **AI Safety Insights Panel**: Live Markdown panel populated by RAG + Groq LLM shift summaries, providing actionable safety recommendations based on recent infraction patterns.
* **Deep Learning Engine Status Widget**: Visualizes model iteration counts, processed frame numbers, and training progress bars for the Spatio-Temporal Graph Convolutional Network (ST-GCN).

### 4.3 Live Detection Tab
* **Real-Time Video Analytics Feed**: Supports video input from:
  * Device Webcam stream (`navigator.mediaDevices.getUserMedia`)
  * Network IP Camera / RTSP streams (via `/api/proxy-stream` backend proxy)
  * Pre-recorded MP4 video file upload
  * Built-in interactive synthetic mock video stream
* **In-Browser & Server-Side Detection Toggle**: Allows switching between fast client-side TF.js detection and high-accuracy server-side ensemble evaluation.
* **PPE Enforcement Rule Checkboxes**: Toggle individual enforcement rules for:
  * Hard Hat (`OSHA 1910.135 / ANSI Z89.1`)
  * Safety Vest (`OSHA 1910.132 / ANSI/ISEA 107`)
  * Face Mask / Respirator (`OSHA 1910.134`)
  * Safety Glasses (`OSHA 1910.133 / ANSI Z87.1`)
* **Interactive Spatial Danger Zone Drawer**: Enables security managers to draw custom multi-point polygon restricted zones directly over the video canvas stream.
* **AI 30-Second Pattern Advisor**: Automated Groq-powered situational briefing module running every 30 seconds to summarize camera activity, detect repeat infraction patterns, and reference applicable OSHA regulations.
* **Live Video Canvas Overlays**: Superimposes color-coded bounding boxes, detection labels, confidence percentage tags, trajectory vectors, and spatial danger zone warnings over the video feed.

### 4.4 CCTV Monitor Tab
* **Multi-Camera Grid View**: Grid selector supporting 1x1, 2x2, and 3x3 layout modes for multi-zone monitoring.
* **Zone Configuration Modal**: Enables operators to add new camera zones by specifying Zone Name, Video Source URL (RTSP/HTTP/Webcam), and Default Risk Category (Low, Medium, High, Critical).

### 4.5 Safety Knowledge Base (RAG) Tab
* **Natural Language Semantic Search**: Search bar querying the local FAISS vector index of OSHA and ISO safety standards using natural language queries (e.g., *"What safety gear is required near high-voltage panels?"*).
* **Quick Query Filter Tags**: Pre-populated search filters including "Machinery PPE", "ISO Distances", "Fire Safety", "Chemical Handling", "Fall Protection", and "Noise Standards".
* **Regulatory Search Results Cards**: Displays retrieved regulatory text chunks, cosine similarity confidence scores, section numbers, and OSHA standard identifiers.
* **Saved Compliance Measures Sidebar**: Panel for bookmarking specific regulatory clauses to include in worker training modules or LLM prompting.

### 4.6 Emergency Distress Alerts Tab
* **Microphone Voice Monitor**: Live audio capture interface leveraging the Web Audio API to detect verbal distress calls (*"Help!"*, *"Fire!"*, *"Worker down!"*).
* **Active Alert Dispatch Queue**: Displays a priority min-heap queue of active emergency alerts showing Zone Name, Timestamp, Urgency Level, and Current Status (`Open` -> `Acknowledged` -> `Resolved`).
* **Audio Announcement Broadcast (TTS)**: Text-to-Speech trigger allowing operators to broadcast synthetic audio safety announcements across factory floor speakers.

### 4.7 Data Privacy & Compliance Page (`data-privacy.html`)
* **Privacy Standards Overview**: Details GDPR compliance, video frame non-retention policies, and worker face anonymization features.

---

## 5. Backend Architecture & Core Modules (`icsi/`)

### 5.1 API Gateway (`api_gateway.py`)
FastAPI application acting as the central coordination hub. Key functionalities include:
* Mounting static frontend assets (`/static`).
* Providing root health check (`/health`) and component readiness reporting.
* Handling frame analysis, compliance queries, video proxies, TTS generation, and violation persistence.

### 5.2 Ensemble PPE Analyzer (`ppe_analyzer.py`)
Computes multi-signal ensemble PPE compliance for detected workers:
* **HSV Color Space Profiling**: Converts RGB regions to HSV color space (`rgb_to_hsv`) and matches pixel distributions against calibrated industrial HSV color profiles for helmets (yellow, red, blue, white), high-visibility vests (orange, green-yellow), masks (white, N95 blue), and safety glasses (dark lens bands).
* **Ensemble Confidence Score**:
  $$\text{Ensemble Score} = (\text{Person Confidence} \times 0.4) + (\text{Average PPE Confidence} \times 0.6)$$
* **Temporal Smoothing**: Requires a PPE violation to persist across at least 2 out of 3 consecutive frames before triggering an official infraction, eliminating false positives caused by temporary occlusion.

### 5.3 Spatio-Temporal Scene Graph Builder (`scene_graph_builder.py`)
Constructs a dynamic directed graph representing spatial entities and relationships:
* **Node Types**: `Worker`, `Machine`, `Zone`, `PPE_Item`.
* **Edge Relational Predicates**: `OPERATES`, `NEAR`, `INSIDE_ZONE`, `WEARS`, `MISSING_PPE`.
* **Serialization**: Converts complex graph structures into JSON payloads for risk computation and API responses.

### 5.4 Baseline Risk Engine (`baseline_risk_engine.py`)
Evaluates spatial hazards using mathematical physics models:
* **Euclidean Proximity**: Calculates 2D spatial distance between entities $d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$.
* **Time-To-Collision (TTC)**: Projects trajectory velocity vectors $(v_x, v_y)$ to estimate collision time:
  $$\text{TTC} = \frac{d}{|\mathbf{v}_1 - \mathbf{v}_2|}$$
* **Dynamic Danger Zone Testing**: Checks whether worker bounding box centroids fall inside user-defined danger zone polygons.

### 5.5 Multimodal RAG Compliance (`multimodal_rag_compliance.py`)
* **Offline Vector Database**: FAISS vector index loaded with chunked OSHA 1910 regulations and ISO 45001 standards.
* **Embeddings Model**: `Sentence-Transformers` (`all-MiniLM-L6-v2`) generating 384-dimensional dense vector embeddings.
* **Retrieval & Mitigation Plan**: Fetches top-$k$ relevant regulatory clauses based on detected missing PPE or spatial hazards and formats actionable compliance plans.

### 5.6 Groq AI Service Integrator (`groq_service.py`)
Integrates with the Groq Cloud API for ultra-fast LLM inference and speech services:
* `query_groq()`: Generic LLM prompt execution.
* `analyze_violation()`: Generates detailed remediation advice for specific PPE infractions.
* `analyze_compliance_summary()`: Generates shift summary reports from compliance statistics.
* `analyze_detection_pattern()`: Processes 30-second history logs to detect chronic safety violations.
* `transcribe_audio()`: Converts raw recorded audio bytes to text using Groq Whisper-large-v3.
* `classify_distress()`: Uses LLM reasoning to analyze transcripts for genuine worker distress vs. ambient background noise.
* `text_to_speech()`: Converts emergency broadcast text into spoken audio stream.

### 5.7 Alert Triage Layer (`alert_triage.py`)
Manages critical emergency alerts with minimal latency:
* **Fuzzy Keyword Filter**: Scans transcripts for distress terms using exact substring matching and Levenshtein distance calculation (max distance of 1 character for single-word matching).
* **Zone Cooldown Lock**: Implements a 30-second cooldown per zone to prevent alert flooding.
* **Priority Min-Heap Queue**: Stores active alerts using a `heapq` queue prioritized by urgency level ($0 = \text{Critical}$, $4 = \text{Low}$).

### 5.8 Violation Store Repository (`violation_store.py`)
Thread-safe persistence layer managing safety infraction logs in `data/violations.json`:
* Supports CRUD operations: Create, Read (with search, date range, and zone filters), Update status/remediation, Delete, and Clear All.
* Computes real-time statistics (total violations, critical count, resolved count, compliance percentage).

---

## 6. End-to-End Data Processing Pipeline

```
┌────────────────────────┐     ┌────────────────────────┐     ┌────────────────────────┐
│  Video Stream / Mic    │ ──> │ Client / Gateway CV    │ ──> │ Ensemble PPE Analyzer  │
│ (Webcam, RTSP, Audio)  │     │ (TF.js / OpenCV)       │     │  (HSV + Temporal)      │
└────────────────────────┘     └────────────────────────┘     └────────────────────────┘
                                                                          │
                                                                          ▼
┌────────────────────────┐     ┌────────────────────────┐     ┌────────────────────────┐
│  Dashboard & Emergency │ <── │  Groq LLM & RAG Engine │ <── │ Scene Graph & Risk     │
│  Alert Queue Update    │     │  (OSHA Context + AI)   │     │ (Euclidean + TTC)      │
└────────────────────────┘     └────────────────────────┘     └────────────────────────┘
```

1. **Ingestion**: Video frames are captured via browser webcam or ingested through the `/api/proxy-stream` proxy endpoint. Worker audio is streamed via `audio-processor.js`.
2. **Object & Signal Detection**: TensorFlow.js or server-side OpenCV identifies worker bounding boxes and extracts pixel grids.
3. **PPE Analysis**: `ppe_analyzer.py` converts ROI pixels to HSV color space, checks color profile thresholds, applies temporal smoothing across recent frames, and identifies missing PPE items.
4. **Scene Graph & Risk Evaluation**: `scene_graph_builder.py` updates node-edge relationships. `baseline_risk_engine.py` calculates Euclidean distances, velocity vectors, and TTC metrics.
5. **RAG & AI Synthesis**: If infractions or distress calls occur, `multimodal_rag_compliance.py` pulls relevant OSHA regulations from FAISS. `groq_service.py` formats natural language remediations or classifies verbal distress.
6. **Dispatch & Display**: Infractions are recorded in `data/violations.json`. Emergency alerts enter `alert_triage.py`'s priority queue. The SPA UI dynamically updates heatmaps, violation counters, and live alerts.

---

## 7. API Gateway Endpoint Reference

| Method | Endpoint | Request Body / Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | None | Serves the main SPA `index.html` frontend |
| `GET` | `/health` | None | Returns component health statuses and violation stats |
| `POST` | `/api/analyze-ppe` | `AnalyzePPERequest` JSON | Main server-side ensemble PPE frame analysis endpoint |
| `GET` | `/api/violations` | `search`, `from_date`, `to_date`, `zone` | Lists stored violations with search and date filters |
| `GET` | `/api/violations/stats` | None | Returns summary statistics of safety violations |
| `POST` | `/api/violations` | `ViolationCreate` JSON | Records a new safety violation and optionally requests AI analysis |
| `GET` | `/api/violations/{id}`| None | Fetches details for a specific violation ID |
| `PATCH` | `/api/violations/{id}`| `ViolationUpdate` JSON | Updates status or remediation notes for a violation |
| `DELETE` | `/api/violations/{id}`| None | Deletes a specific violation record |
| `DELETE` | `/api/violations` | None | Clears all violation records from database |
| `POST` | `/api/violations/{id}/remediate` | None | Triggers Groq AI to generate remediation advice for a record |
| `POST` | `/api/violation-alert` | `ViolationAlertRequest` JSON | Triggers instant AI pattern analysis for a new infraction |
| `POST` | `/api/detection-pattern` | `DetectionPatternRequest` JSON | Generates a 30-second situational safety advisor report |
| `POST` | `/api/compliance-briefing` | `ComplianceStatsRequest` JSON | Generates executive safety briefing from compliance stats |
| `GET` | `/api/proxy-stream` | `url` query parameter | Proxies HTTP/RTSP MJPEG camera video streams to bypass CORS |
| `POST` | `/api/audio-distress` | Form Data (`zone`, `audio` file) | Receives recorded audio, transcribes via Whisper, and triages distress |
| `GET` | `/api/emergency-alerts` | None | Returns active emergency alerts sorted by urgency level |
| `PATCH` | `/api/emergency-alerts/{id}` | `status` query parameter | Updates alert status (`Open`, `Acknowledged`, `Resolved`) |
| `POST` | `/api/tts` | `TTSRequest` JSON | Generates spoken audio stream from text input |
| `POST` | `/process-frame` | `FrameRequest` JSON | Legacy endpoint for spatio-temporal scene graph pipeline |
| `POST` | `/groq-ai` | `GroqLLMRequest` JSON | Direct Groq LLM query endpoint |
| `POST` | `/query-regulation` | `QueryRegulationRequest` JSON | Direct vector database search endpoint for OSHA regulations |

---

## 8. Configuration & Environment Variables

System configurations are managed via environment variables and `icsi/config.json`:

### 8.1 Environment Variables
* `GROQ_API_KEY`: API key for accessing Groq Cloud services (LLM, Whisper STT, TTS). If absent, the platform automatically switches to local fallback modes.
* `PORT`: Server port (Default: `8000`).
* `HOST`: Server host IP (Default: `127.0.0.1` or `0.0.0.0`).

### 8.2 System Configuration (`icsi/config.json`)
```json
{
  "distress_keywords": [
    "help", "fire", "emergency", "worker down", "explosion",
    "stuck", "medical", "stop machine", "gas leak", "injury"
  ],
  "cooldown_seconds": 30.0,
  "default_risk_threshold": 0.75
}
```

---

## 9. Setup, Installation & How to Run

### Step 1: Install Dependencies
Ensure Python 3.10+ is installed. Install all required dependencies using:
```bash
pip install -r requirements.txt
```

### Step 2: Set Environment Variables (Optional)
To enable Groq LLM intelligence, set your Groq API key in PowerShell:
```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
```

### Step 3: Run Command-Line Demonstration
To verify the scene graph builder, physics risk engine, and RAG compliance module without launching a web server:
```bash
python run_demo.py
```

### Step 4: Launch the ICSI Web Platform & API Gateway
Launch the server using Uvicorn:
```bash
uvicorn icsi.api_gateway:app --reload --host 127.0.0.1 --port 8000
```
Or execute the automated batch script:
```cmd
run_all.bat
```

### Step 5: Access the Web Application
Open your web browser and navigate to:
* **Dashboard SPA**: [http://localhost:8000/](http://localhost:8000/) or [http://localhost:8000/static/index.html](http://localhost:8000/static/index.html)
* **Interactive API Documentation (Swagger UI)**: [http://localhost:8000/docs](http://localhost:8000/docs)
* **ReDoc API Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 10. Testing & Utility Scripts

* `run_demo.py`: End-to-end command line test script that builds a mock scene graph, runs TTC physics checks, queries FAISS vector regulations, and outputs a formatted safety audit log.
* `icsi/test_distress_pipeline.py`: Integration test verifying audio transcription, keyword fuzzy matching, distress classification, and alert triage min-heap queuing.
* `test_tiebreak.py`: Unit test validating priority queue tie-breaking logic under high alert concurrency.
* `fix_ui.py` / `fix_html_clean.py`: Code formatting and UI patch verification utilities.
