# 🛡️ Industrial Cognitive Safety Intelligence (ICSI)

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-FastAPI-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Vision AI](https://img.shields.io/badge/Computer_Vision-YOLOv8%20%7C%20ByteTrack-FF6F00.svg)](https://ultralytics.com)
[![Embeddings & Search](https://img.shields.io/badge/Vector_DB-FAISS%20%7C%20MiniLM-informational.svg)](https://github.com/facebookresearch/faiss)
[![LLM Reasoning](https://img.shields.io/badge/LLM_Engine-Groq_Cloud_Llama_3-f55036.svg)](https://groq.com)
[![Standards Compliance](https://img.shields.io/badge/Compliance-OSHA_1910_%7C_ISO_45001-brightgreen.svg)](https://www.osha.gov/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Build Status](https://img.shields.io/badge/Tests-Passing-success.svg)](tests/)

> **Autonomous AI framework for real-time industrial hazard detection, Spatio-Temporal Scene Graph reasoning, dynamic physics-based risk projection, multimodal regulatory compliance (OSHA/ISO), and automated root-cause forensic investigation.**

---

## 📑 Table of Contents
1. [Executive Overview & Paradigm Shift](#-executive-overview--paradigm-shift)
2. [Key Innovations & Technical Capabilities](#-key-innovations--technical-capabilities)
3. [System Architecture & Dataflow](#-system-architecture--dataflow)
4. [Mathematical Formulation](#-mathematical-formulation)
5. [Repository Structure](#-repository-structure)
6. [Core Modules Breakdown](#-core-modules-breakdown)
7. [Installation & Quickstart Guide](#-installation--quickstart-guide)
8. [API Gateway & WebSocket Reference](#-api-gateway--websocket-reference)
9. [Mission Control Dashboard Features](#-mission-control-dashboard-features)
10. [Test Suite & Automated Verification](#-test-suite--automated-verification)
11. [Grounding Datasets & Performance Targets](#-grounding-datasets--performance-targets)
12. [Ethical Safeguards & Data Privacy](#-ethical-safeguards--data-privacy)
13. [License & Acknowledgments](#-license--acknowledgments)

---

## 🔬 Executive Overview & Paradigm Shift

Traditional computer vision in industrial manufacturing operates under the **independent frame assumption**: running standard object detection (e.g. YOLO, Faster R-CNN) on isolated snapshots to classify whether a worker is wearing a hard hat or reflective vest. 

These legacy methods suffer from four critical operational blind spots:
1. **Lack of Spatio-Temporal Context**: A worker standing near a parked forklift is compliant; the same worker crossing behind a reversing forklift at $2\text{ m/s}$ is in immediate mortal danger. Static frame detectors cannot infer velocity vectors, acceleration, or trajectory convergence.
2. **Zone Blindness**: A worker without safety goggles in an office walkway is compliant, but entering an active abrasive-blasting or grinding zone without eye protection is a critical infraction.
3. **Absence of Regulatory Grounding**: Traditional alarms produce generic sirens or buzzers, leaving safety officers unable to trace violations back to explicit regulatory codes (OSHA, ANSI, ISO).
4. **Black-Box Forensics**: Neural networks output raw probability scores, offering zero auditable causal explanations for incident reporting and insurance audits.

**Industrial Cognitive Safety Intelligence (ICSI)** transforms surveillance cameras from passive passive video recorders into an **autonomous cognitive safety layer**:

| Feature Dimension | Legacy Surveillance CV | Video Anomaly Detection (VAD) | **ICSI Cognitive Framework (This Work)** |
| :--- | :--- | :--- | :--- |
| **Data Topology** | Single-frame bounding boxes | Spatio-temporal video cubes / Optical flow | **Attributed Spatio-Temporal Scene Graphs $G_t(V,E)$** |
| **Context Integration** | Isolated classes (Hard Hat / Vest) | Latent reconstruction error | **Multi-zone spatial logic + Machine telemetry + OSHA/ISO RAG** |
| **Temporal Horizon** | $0$ (Instantaneous frame) | $10-30$ frame sliding window | **Long-term predictive trajectory projection & State Machines** |
| **Explainability** | Class activation maps | Latent reconstruction heatmaps | **Dual-Channel: Grad-CAM + SHAP + LLM Root-Cause Verifier** |
| **Distress Response** | Manual siren button | Unsupervised outlier flags | **Real-Time Web Audio distress triage + Priority Min-Heap** |

---

## ⚡ Key Innovations & Technical Capabilities

### 1. 👁️ Real-Time Vision & Pose Tracking
* **Ensemble Perception**: YOLOv8 neural network trained on multi-class industrial PPE (Hard Hats, Safety Vests, Face Masks, Safety Glasses) paired with ByteTrack for high-precision temporal tracking.
* **17-Keypoint Human Pose Estimation**: Runs `yolov8n-pose` to detect worker posture (standing, kneeling, slumped, or fallen) and mobile device distraction gestures (hand-to-ear keypoint geometry).
* **Color Profiling & Temporal Smoothing**: Multi-signal HSV color profiling with 3-frame temporal voting eliminates transient occlusion false alarms.

### 2. 🌐 Spatio-Temporal Scene Graphs (STSGs)
* Dynamic relational graphs where **Nodes** represent workers, heavy machinery (forklifts, overhead cranes), hazardous equipment, and zones.
* **Directed Edges** encode instantaneous physical and operational predicates: `OPERATES`, `NEAR`, `WEARS`, `MISSING_PPE`, `INSIDE_RESTRICTED_ZONE`.

### 3. ⏱️ Kinematic Risk & Physics Engine
* **Euclidean Proximity Matrix**: Real-time distance calculus between personnel and heavy machinery.
* **Time-to-Collision (TTC) Vectors**: Projects instantaneous trajectory velocity vectors $(v_x, v_y)$ to forecast collisions seconds before physical impact:
  $$\text{TTC} = \frac{\|\mathbf{x}_w - \mathbf{x}_m\|}{\|\mathbf{v}_w - \mathbf{v}_m\|}$$
* **Interactive Dynamic Danger Zones**: Polygonal restricted areas drawn directly over live video feeds with ray-casting point-in-polygon intrusion alerts.

### 4. 📚 Multimodal RAG Regulatory Engine
* Offline **FAISS** vector database paired with `Sentence-Transformers` (`all-MiniLM-L6-v2`) dense embeddings (384-dim).
* Indexes comprehensive chunks of **OSHA 1910** regulations and **ISO 45001** standards.
* Automatically correlates visual infractions with statutory guidelines and outputs citation-backed remediation steps in natural language.

### 5. 🤖 Autonomous InvestigatorAgent & Verifier AI
* LLM-driven forensic investigator powered by Groq Cloud models (`Llama 3`, `Mixtral`).
* Generates structured incident briefs containing **Timeline Reconstruction**, **Primary Root Cause**, **Contributing Factors**, and **Corrective Actions**.
* **Citation Verifier**: Validates every statement against raw immutable event logs `[EVENT_ID]`, strictly filtering out ungrounded model hallucinations.

### 6. 🎙️ Voice Emergency Triage & Sentinel AI
* Browser-based **Web Audio API** worklet for real-time verbal distress detection (*"Help!"*, *"Fire!"*, *"Worker down!"*).
* Levenshtein distance fuzzy keyword matching with 30-second zone cooldown locks.
* Thread-safe priority min-heap (`heapq`) scheduling emergency dispatch tickets based on severity level ($0 = \text{Critical}$ to $4 = \text{Low}$).
* Emergency Text-to-Speech (TTS) synthesized audio broadcasts to factory floor PA systems.

---

## 🏗️ System Architecture & Dataflow

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion Layer"]
        CAM["CCTV / RTSP Stream (30 FPS)"]
        MIC["Floor Audio / Web Audio API"]
        TEL["Machinery Telemetry (MQTT/Modbus)"]
    end

    subgraph PERCEPTION ["2. Perception & Tracking Layer"]
        YOLO["YOLOv8 PPE Detector"]
        POSE["Pose Estimator (17 Keypoints)"]
        TRACK["ByteTrack Temporal Tracker"]
        CAM --> YOLO & POSE
        YOLO --> TRACK
        POSE --> TRACK
    end

    subgraph REASONING ["3. Cognitive Graph & Risk Engines"]
        STSG["Scene Graph Builder G_t(V, E)"]
        PHYS["Physics Risk Engine (TTC & Proximity)"]
        STATE["Condition State Machine"]
        TRACK --> STSG
        TEL --> STSG
        STSG --> PHYS
        STSG --> STATE
    end

    subgraph COMPLIANCE ["4. Regulatory RAG & Knowledge Store"]
        FAISS[("FAISS Vector Index: OSHA 1910 & ISO 45001")]
        RAG["Multimodal RAG Retriever"]
        PHYS --> RAG
        FAISS <--> RAG
    end

    subgraph INVESTIGATION ["5. LLM Forensic Investigator"]
        AGENT["InvestigatorAgent (Groq LLM)"]
        VERIFY["Claim Verifier & Anti-Hallucination"]
        STORE[("Immutable Event Store (SQLite/JSON)")]
        STATE --> STORE
        STORE --> AGENT
        AGENT --> VERIFY
    end

    subgraph PRESENTATION ["6. Mission Control & Emergency Dispatch"]
        WS["WebSocket Broadcaster"]
        DASH["Cyberpunk SPA Dashboard (Canvas Heatmaps)"]
        AUDIO_TRIAGE["Voice Distress Min-Heap Queue"]
        TTS["Audio Broadcast (TTS)"]
        MIC --> AUDIO_TRIAGE
        VERIFY --> WS
        RAG --> WS
        WS --> DASH
        AUDIO_TRIAGE --> TTS
    end
```

---

## 📐 Mathematical Formulation

### 1. Attributed Spatio-Temporal Scene Graph
At time step $t$, the factory environment is modeled as a directed, attributed graph:
$$G_t = (V_t, E_t)$$
Where:
* $V_t = \{v_i\}$ denotes entity nodes (workers, machines, hazard zones, PPE gear). Each node holds attributes $A(v_i) = \{c_i, \mathbf{b}_i, \mathbf{v}_i, s_i\}$, where $c_i$ is class identity, $\mathbf{b}_i \in \mathbb{R}^4$ is bounding box coordinates, $\mathbf{v}_i$ is the velocity vector, and $s_i$ is operating status (`IDLE`, `OPERATING`, `REVERSING`).
* $E_t = \{e_{ij}\}$ denotes directed relational edges parameterized by relational predicates $r_{ij} \in \{\text{operates}, \text{near}, \text{inside}, \text{wearing}, \text{violates}\}$.

### 2. Dynamic Predictive Hazard Score
The instantaneous collision risk $R_t(w_i, m_j)$ between worker $w_i$ and machine $m_j$ is given by:
$$R_t(w_i, m_j) = \sigma \left( \lambda_1 \cdot \psi_{\text{spatial}}(w_i, m_j) + \lambda_2 \cdot \phi_{\text{temporal}}(w_i, m_j) + \lambda_3 \cdot \Omega_{\text{mach}}(m_j) - \sum_{p \in \mathcal{P}_i} \delta_{\text{PPE}}(p) \right)$$

* $\sigma(z) = \frac{1}{1 + e^{-z}}$ normalizes risk into the $[0, 1]$ interval.
* $\psi_{\text{spatial}}(w_i, m_j) = \max \left( 0, 1 - \frac{d(w_i, m_j)}{d_{\text{critical}}} \right)$ measures spatial proximity decay.
* $\phi_{\text{temporal}}(w_i, m_j) = \max \left( 0, \frac{\mathbf{v}_{w_i} \cdot \mathbf{v}_{m_j}}{\|\mathbf{v}_{w_i}\| \|\mathbf{v}_{m_j}\|} \right) \cdot \exp\left( -\text{TTC}(w_i, m_j) \right)$ models directional trajectory convergence and Time-to-Collision urgency.
* $\Omega_{\text{mach}}(m_j)$ is the operational danger weight of machine $m_j$.
* $\delta_{\text{PPE}}(p)$ represents protective index coefficients (e.g., Hard Hat = $+0.2$, Vest = $+0.2$).

---

## 📂 Repository Structure

```
Industrial-Cognitive-Safety-Intelligence-ICSI/
├── icsi/                             # Core Python Package
│   ├── active_learning/              # Uncertainty sampling & annotation pipelines
│   ├── assistant/                    # Conversational safety copilot router & tools
│   ├── causal/                       # Causal inference and DAG hazard attribution
│   ├── condition/                    # Temporal state machines & rule compilation
│   ├── events/                       # Immutable event store & schema definitions
│   ├── investigation/                # Multi-frame video job worker & track stitching
│   ├── investigator/                 # Autonomous LLM investigator agent & claim verifier
│   ├── rules/                        # Domain Specific Language (DSL) & rule compiler
│   ├── synthetic/                    # Synthetic scene & coordinate generators
│   ├── alert_cooldown.py             # Sliding window alert rate-limiting
│   ├── alert_triage.py               # Fuzzy keyword matching & Priority Min-Heap
│   ├── api_gateway.py                # FastAPI REST & WebSocket server
│   ├── baseline_risk_engine.py       # Physics, Euclidean proximity, and TTC vectors
│   ├── groq_service.py               # Groq Cloud LLM, Whisper STT, TTS, & Vision API
│   ├── multimodal_rag_compliance.py  # Local FAISS vector store & Sentence-Transformers
│   ├── pose_estimator.py             # 17-keypoint pose estimation & posture analysis
│   ├── ppe_analyzer.py               # HSV color profiling & multi-signal PPE ensemble
│   ├── scene_graph_builder.py        # Spatio-Temporal Scene Graph relational builder
│   ├── tracker.py                    # ByteTrack multi-object temporal tracking
│   ├── violation_store.py            # Local JSON violation persistence layer
│   ├── ws_broadcaster.py             # Real-time WebSocket event broadcaster
│   └── yolo_detector.py              # YOLOv8 PPE detector with CLAHE pre-processing
├── static/                           # Mission Control Dashboard Frontend
│   ├── app.js                        # Client application logic, TF.js, & WebSocket handler
│   ├── style.css                     # Cyberpunk dark design system & responsive layout
│   ├── index.html                    # Single-Page Application (SPA) layout
│   ├── audio-processor.js            # Web Audio API worklet for voice distress capture
│   └── data-privacy.html             # Worker data protection and GDPR compliance page
├── tests/                            # Comprehensive Automated Test Suite
│   ├── integration/                  # End-to-end integration and API verification tests
│   ├── test_smoke.py                 # Core subsystem smoke test
│   ├── test_behavior_engine.py       # Fall, slump, and fatigue state verification
│   ├── test_cell_phone_and_severity.py # Mobile distraction and severity scoring tests
│   ├── test_condition.py             # Condition rule compiler & state machine tests
│   ├── test_dashboard_api.py         # Dashboard REST endpoint unit tests
│   ├── test_investigator.py          # LLM forensic investigator & verifier tests
│   ├── test_tiebreak.py              # Alert queue priority tie-breaking unit test
│   └── ...                           # Over 90+ automated test specifications
├── docs/                             # Architecture blueprints & technical notes
├── requirements.txt                  # Python dependencies manifest
├── feature_flags.json                # Dynamic runtime capability feature toggles
├── run_demo.py                       # Standalone CLI pipeline demonstrator
├── run_all.bat                       # Windows one-click environment launcher
├── research_proposal.md              # Research proposal & mathematical specification
└── website_info.md                   # Comprehensive platform feature manual
```

---

## 🛠️ Installation & Quickstart Guide

### Prerequisites
* **Python**: 3.10, 3.11, or 3.12
* **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS
* **Hardware**: GPU recommended (NVIDIA CUDA 11.8+) for live YOLO inference; CPU fully supported via lightweight fallbacks.

### Step 1: Clone the Repository
```bash
git clone https://github.com/parthdahiphale6363-ui/Industrial-Cognitive-Safety-Intelligence-ICSI-.git
cd Industrial-Cognitive-Safety-Intelligence-ICSI-
```

### Step 2: Set Up Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables (Optional)
To enable Groq Cloud ultra-fast LLM reasoning, speech-to-text, and automated investigations, set your API key:
```bash
# Windows (PowerShell)
$env:GROQ_API_KEY="gsk_your_groq_api_key_here"

# Windows (Command Prompt)
set GROQ_API_KEY=gsk_your_groq_api_key_here

# Linux / macOS
export GROQ_API_KEY="gsk_your_groq_api_key_here"
```
*(Note: If no API key is provided, the platform automatically engages deterministic offline rule engines and local fallback analyzers).*

### Step 5: Run the Standalone CLI Demo
Execute the full cognitive reasoning pipeline directly from the command line:
```bash
python run_demo.py
```
This script initializes the scene graph, executes kinematic TTC risk calculations, queries the FAISS vector database for relevant OSHA guidelines, and prints a safety audit report to the terminal.

### Step 6: Launch the Web Platform
Start the FastAPI server via Uvicorn:
```bash
uvicorn icsi.api_gateway:app --reload --host 127.0.0.1 --port 8000
```
Or execute the automated batch launcher on Windows:
```cmd
run_all.bat
```

Open your browser and navigate to:
* 🖥️ **Mission Control Dashboard**: [http://localhost:8000/](http://localhost:8000/)
* 📖 **Interactive Swagger API Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
* 📑 **ReDoc Technical Schema**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 📡 API Gateway & WebSocket Reference

The API Gateway exposes REST and WebSocket interfaces for enterprise integration:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | System health check, component status, and active violation stats |
| `POST` | `/api/detect-yolo` | Server-side YOLOv8 + Pose + ByteTrack inference on base64 image frames |
| `POST` | `/api/analyze-ppe` | Ensemble multi-signal PPE compliance verification |
| `GET` | `/api/violations` | Query logged violations with date range, zone, and search filters |
| `POST` | `/api/violations` | Create violation log and trigger automated Groq AI remediation |
| `POST` | `/api/investigate` | Trigger autonomous LLM investigator report on recorded incidents |
| `POST` | `/api/detection-pattern` | Generate 30-second situational briefing and supervisor advisories |
| `POST` | `/api/audio-distress` | Ingest worker audio, transcribe with Whisper, and dispatch distress ticket |
| `GET` | `/api/emergency-alerts` | Retrieve priority min-heap active emergency alerts |
| `PATCH`| `/api/emergency-alerts/{id}` | Update alert status (`Open` $\to$ `Acknowledged` $\to$ `Resolved`) |
| `POST` | `/api/tts` | Convert emergency broadcast text into spoken MP3 audio stream |
| `POST` | `/query-regulation` | Direct FAISS vector search across indexed OSHA & ISO standards |
| `WS` | `/ws/alerts` | Real-time bi-directional WebSocket stream for live incident broadcasts |

---

## 🖥️ Mission Control Dashboard Features

The web frontend provides an enterprise Single Page Application (SPA) designed with a **Cyberpunk Industrial Aesthetic**:

* 🗺️ **Spatio-Temporal Canvas Heatmap**: Visualizes worker trajectories, motion trails, safe walking corridors, and danger zones in real-time.
* 🎥 **Multi-Camera CCTV Matrix**: Monitor multiple camera zones (1x1, 2x2, 3x3 layouts) with RTSP/MJPEG proxy integration.
* 🛑 **Interactive Danger Zone Polygon Drawer**: Click-to-draw custom restricted areas over video streams with automatic ray-cast intrusion alerts.
* 📋 **OSHA & ISO Compliance RAG Search**: Natural language query engine with pre-built tags for *Machinery Distances*, *Fall Protection*, *Chemical PPE*, and *Fire Safety*.
* 🚨 **Priority Emergency Dispatch Queue**: Live min-heap ticket desk displaying audio and visual distress alerts categorized by severity.
* 🎙️ **Voice Sentinel & Floor PA Broadcast**: Audio distress monitoring paired with instant Text-to-Speech floor broadcast triggers.

---

## 🧪 Test Suite & Automated Verification

The repository includes a comprehensive, modular test suite covering unit, behavioral, and integration testing:

```bash
# Run all unit and smoke tests
pytest tests/test_smoke.py tests/test_tiebreak.py tests/test_behavior_engine.py

# Run condition compiler and severity tests
pytest tests/test_cell_phone_and_severity.py tests/test_condition.py

# Run dashboard API tests
pytest tests/test_dashboard_api.py
```

### Verified Test Suites:
* ✅ **Perception & Tracking**: Verified worker tracking continuity and bounding box confidence scaling.
* ✅ **Posture & Fall State Machine**: Validates rapid fall detection, slow collapse slumping, and cell phone distraction posture.
* ✅ **Alert Triage Min-Heap**: Verifies priority ordering and timestamp tie-breaking under high-concurrency alert flooding.
* ✅ **DSL & Rule Compiler**: Tests compilation of natural language safety constraints into executable AST state machines.
* ✅ **Investigator Verifier**: Validates strict anti-hallucination citation checks against recorded database events.

---

## 📊 Grounding Datasets & Performance Targets

To maintain rigorous scientific grounding, the perception and relational layers are benchmarked against industry-standard datasets:

1. **Roboflow Construction Safety Dataset**: Grounding for worker, heavy vehicle, and scaffolding bounding box localization.
2. **CPPE-5 (Industrial & Medical PPE)**: Multi-class benchmark for hard hats, coveralls, face shields, gloves, and masks.
3. **Ultralytics Construction-PPE**: High-occlusion, low-light PPE verification baselines.

### Target Performance Metrics:
* **Perception Target**: $mAP_{50-95} \ge 88\%$ for multi-class industrial PPE and worker localization.
* **Temporal Tracking Target**: $\text{MOTA} \ge 82\%$ (Multi-Object Tracking Accuracy on ByteTrack).
* **Risk Prediction Accuracy**: $\text{F1-Score} \ge 92\%$ for dangerous proximity and TTC classifications.
* **Edge Inference Latency**: $\le 45\text{ ms}$ per frame budget (benchmarked on NVIDIA Jetson Orin AGX profile).

---

## 🛡️ Ethical Safeguards & Data Privacy

The ICSI framework is built according to the **Privacy by Design** standard for workplace safety:
* **No Facial Recognition**: The system explicitly does not perform biometric facial recognition or worker identity fingerprinting.
* **Symbolic Scene Graph Storage**: High-risk cameras can be configured to discard raw video frames immediately after inference, storing only abstract mathematical scene graph coordinates ($G_t$).
* **Edge Processing**: Video feeds are processed entirely on-premises on local edge gateways to eliminate unauthorized third-party cloud streaming.
* **Auditable Explainability**: All automated alerts provide transparent mathematical derivations (distance, velocity vectors, and OSHA standard clauses), preventing arbitrary or discriminatory safety flagging.

---

## 📄 License & Acknowledgments

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

Developed with inspiration from:
* **OSHA** (Occupational Safety and Health Administration) Standards 29 CFR 1910.
* **ISO 45001:2018** (Occupational Health and Safety Management Systems).
* **Ultralytics YOLOv8** Computer Vision Architecture.
* **Groq Cloud** for high-throughput, low-latency AI inference.

---

<p align="center">
  <b>Industrial Cognitive Safety Intelligence (ICSI)</b><br>
  <i>Empowering Autonomous, Predictive, and Explainable Safety for the Modern Factory Floor.</i>
</p>
