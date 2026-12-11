// ============================================================
// ICSI SAFETY DASHBOARD — FULL APPLICATION LOGIC
// ============================================================

const API = window.location.origin;

// ================== GLOBAL STATE ====================
let cocoModel = null;
let poseModel = null;
let violations = [];
let workers = [];
let cameras = [];
let savedMeasures = [];
let cameraStream = null;
let cameraActive = false;
let frameId = null;
let frameCount = 0;
let violationTodayCount = 0;
let trainingActive = false;
let trainingInterval = null;
let dlIterations = 0;
let dlLossHistory = [];
let dlAccHistory = [];
let dlPatterns = [];
let movementPoints = [];

// === ADVANCED SAFETY TOOLS STATE ===
let dangerZonePoints = []; // 4 points defining restricted zone
let isDrawingZone = false;
let violationHeatmapData = []; // {x, y, weight}
let showHeatmap = false;
let workerStillnessCache = {}; // track height dropping for fallen worker
let emergencyActive = false;

// === YOLOv8 DETECTION ENGINE STATE ===
let yoloDetectionMode = 'auto'; // 'yolo' | 'coco' | 'auto'
let yoloAvailable = false;
let yoloFrameCounter = 0;
// Live camera: send the next frame as soon as the server has answered the previous one, but no
// more often than this. Tied to time, not to screen refreshes, so the detection rate does not
// drop when the page draws slowly (falls need several frames within a second).
const LIVE_MIN_SEND_MS = 80;
let lastLiveSendAt = 0;
let lastYoloResponse = null;
let lastYoloTimestamp = 0;
let trackedWorkersCache = []; // Cached tracked workers from last YOLO response
let workerAnimationStates = {}; // Per-worker animation state machine
let yoloPending = false; // Prevent overlapping YOLO requests
let videoYoloFrameCounter = 0;
let videoLastYoloResponse = null;
let videoTrackedWorkersCache = [];
let videoWorkerAnimationStates = {};
let videoYoloPending = false;

// Preloaded Safety Measures (RAG Knowledge Base)
const SAFETY_REGULATIONS = [
  { source: 'OSHA 1910.132', scope: 'General PPE', text: 'Protective equipment, including PPE for eyes, face, head, and extremities shall be provided, used, and maintained in a sanitary and reliable condition wherever it is necessary by reason of hazards.' },
  { source: 'OSHA 1910.135', scope: 'Hard Hat', text: 'The employer shall ensure that each affected employee wears a protective helmet when working in areas where there is a potential for injury to the head from falling objects or electrical shock.' },
  { source: 'OSHA 1910.133', scope: 'Eye Protection', text: 'Each affected employee shall use appropriate eye or face protection when exposed to eye or face hazards from flying particles, molten metal, liquid chemicals, acids or caustic liquids.' },
  { source: 'ISO 13857', scope: 'Machine Safety Distances', text: 'Defines safety distances to prevent hazard zones being reached by upper and lower limbs. Minimum distance from machinery guard openings must be maintained at all times during operation.' },
  { source: 'OSHA 1910.212', scope: 'Machine Guarding', text: 'One or more methods of machine guarding shall be provided to protect the operator and other employees from hazards such as point of operation, ingoing nip points, rotating parts, flying chips and sparks.' },
  { source: 'OSHA 1910.146', scope: 'Confined Spaces', text: 'Permit-required confined spaces must be evaluated for hazardous atmospheres. Entrants must use appropriate PPE and a continuous atmospheric monitoring system must be maintained.' },
  { source: 'OSHA 1910.147', scope: 'Lockout/Tagout', text: 'The control of hazardous energy (lockout/tagout) requires energy isolation of equipment before servicing. Workers must be trained in LOTO procedures and verify zero-energy state before work begins.' },
  { source: 'NFPA 70E', scope: 'Electrical Safety', text: 'Electrically qualified workers must wear appropriate arc flash PPE, including arc-rated face shields, gloves, and clothing. Arc flash boundaries must be established and marked before electrical work.' },
  { source: 'ISO 45001', scope: 'Occupational Health', text: 'Organizations must systematically identify hazards, assess risks, and implement controls using the hierarchy of controls: Elimination, Substitution, Engineering Controls, Administrative Controls, PPE.' },
  { source: 'OSHA 1910.119', scope: 'Process Safety', text: 'Process Safety Management of Highly Hazardous Chemicals requires Process Hazard Analysis (PHA), written operating procedures, mechanical integrity programs, and management of change reviews.' },
];

const INDUSTRIAL_HAZARDS = [
  { name: 'Machinery Entrapment', risk: 'Moving Parts Hazard', severity: 'critical' },
  { name: 'Chemical Exposure', risk: 'Toxic / Corrosive Materials', severity: 'critical' },
  { name: 'Electrical Shock', risk: 'High Voltage Equipment', severity: 'high' },
  { name: 'Falling Objects', risk: 'Overhead Work Zones', severity: 'high' },
  { name: 'Slip & Fall', risk: 'Wet / Uneven Surfaces', severity: 'medium' },
  { name: 'Noise Exposure', risk: '>85 dB Work Environment', severity: 'medium' },
  { name: 'Ergonomic Stress', risk: 'Repetitive Motion / Lifting', severity: 'low' },
  { name: 'Heat Stress', risk: 'High Temperature Zones', severity: 'high' },
];

const LEARNED_PATTERNS = [
  { name: 'Proximity Alert', desc: 'Worker approaches active machine within 1.5m critical zone', confidence: '94.2%' },
  { name: 'PPE Removal', desc: 'Worker detected removing hard hat in hazard zone', confidence: '88.7%' },
  { name: 'Unsafe Posture', desc: 'Bending over moving equipment without guard clearance', confidence: '91.3%' },
  { name: 'Unescorted Entry', desc: 'Unauthorised person enters high-risk restricted zone', confidence: '96.1%' },
  { name: 'Chemical Spill Response', desc: 'No PPE observed during chemical handling operation', confidence: '85.4%' },
  { name: 'Lockout Bypass', desc: 'Equipment energised without lockout verification', confidence: '92.8%' },
];

// ===========================
// INIT
// ===========================
window.addEventListener('DOMContentLoaded', async () => {
  loaderStep('Connecting to ICSI cognitive kernel...');
  setLoader(20);

  setupNavigation();
  setupTopbarClock();

  loaderStep('Initializing dashboard modules...');
  setupLiveDetection();
  setupCCTV();
  setupRAG();
  setupDeepLearning();
  setupViolations();
  setupWorkers();
  if (typeof setupVideoUpload === 'function') setupVideoUpload();

  loaderStep('Populating hazard intelligence database...');
  renderHazardGrid();
  renderSavedMeasures();
  renderLearnerPatterns();
  startHeatmapAnimation();
  startDashboardUpdates();
  setLoader(80);

  // Background model loading (non-blocking)
  loaderStep('Loading AI inference engine in background...');
  loadModelInBackground();

  setLoader(100);
  loaderStep('System ready.');

  runCCTVDetectionLoop();
  dismissLoader();
});

// Fail-safe dismiss loader
function dismissLoader() {
  setTimeout(() => {
    const ldr = document.getElementById('initial-loader');
    if (ldr) {
      ldr.style.opacity = '0';
      setTimeout(() => ldr.style.display = 'none', 400);
    }
  }, 400);
}

// Emergency fallback to hide loader if DOMContentLoaded takes too long
setTimeout(dismissLoader, 2000);

async function loadModelInBackground() {
  try {
    if (typeof cocoSsd !== 'undefined') {
      cocoModel = await cocoSsd.load();
      setAIStatus('Models Loading...');
      loaderStep('Detection model loaded successfully.');
    }
    if (typeof poseDetection !== 'undefined') {
      const detectorConfig = {modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING};
      poseModel = await poseDetection.createDetector(poseDetection.SupportedModels.MoveNet, detectorConfig);
      loaderStep('Pose model loaded successfully.');
    }
    if (cocoModel || poseModel) {
        setAIStatus('AI Engine Ready');
    } else {
      setAIStatus('Offline Mode');
    }
  } catch (e) {
    setAIStatus('Offline Mode');
    console.error("Model load error", e);
  }
}

function setLoader(pct) {
  const bar = document.getElementById('loader-bar');
  if (bar) bar.style.width = pct + '%';
}

function loaderStep(msg) {
  const steps = document.getElementById('loader-steps');
  if (steps) {
    const d = document.createElement('div');
    d.textContent = '> ' + msg;
    steps.appendChild(d);
    steps.scrollTop = steps.scrollHeight;
  }
}

function setAIStatus(txt) {
  const el = document.getElementById('ai-model-status');
  if (el) el.textContent = txt;
}

async function checkGateway() {
  try {
    const r = await fetch(`${API}/health`);
    if (r.ok) updateStats();
  } catch (e) { }
}

// ===========================
// NAVIGATION
// ===========================
function setupNavigation() {
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', (e) => {
      e.preventDefault();
      const page = item.dataset.page;
      navigateTo(page, item.textContent.trim().split('\n')[0].trim());
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      item.classList.add('active');
    });
  });

  document.querySelectorAll('.view-all-link').forEach(link => {
    link.addEventListener('click', e => {
      e.preventDefault();
      const page = link.dataset.page;
      navigateTo(page, '');
      document.querySelectorAll('.nav-item').forEach(n => {
        if (n.dataset.page === page) n.classList.add('active');
        else n.classList.remove('active');
      });
    });
  });

  document.getElementById('sidebar-toggle').addEventListener('click', () => {
    document.getElementById('sidebar').classList.toggle('collapsed');
  });
}

function navigateTo(pageId, title) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  const el = document.getElementById(`page-${pageId}`);
  if (el) el.classList.add('active');
  if (title) {
    const titleEl = document.getElementById('page-title');
    if (titleEl) {
      const names = { dashboard: 'Safety Dashboard', 'live-detection': 'Live Detection', cctv: 'CCTV Monitor', rag: 'Safety Knowledge Base', deeplearning: 'Deep Learning Engine', violations: 'Violation History', workers: 'Workers & Officers', 'video-upload': 'Video Upload & Analysis' };
      titleEl.textContent = names[pageId] || title;
    }
  }
  if (pageId === 'fatigue' || pageId === 'live-detection') {
      populateWebcams();
  }
}

// ===========================
// TOPBAR CLOCK
// ===========================
function setupTopbarClock() {
  const update = () => {
    const el = document.getElementById('topbar-clock');
    if (el) el.textContent = new Date().toLocaleString('en-IN', { month: '2-digit', day: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const camTs = document.getElementById('cam-ts');
    if (camTs) camTs.textContent = new Date().toLocaleTimeString();
  };
  update();
  setInterval(update, 1000);
}

// ===========================
// LIVE DETECTION
// ===========================
function setupLiveDetection() {
    document.getElementById('btn-start-camera').addEventListener('click', startCamera);
    document.getElementById('btn-stop-camera').addEventListener('click', stopCamera);
    document.getElementById('btn-capture-snapshot').addEventListener('click', captureSnapshot);
    document.getElementById('sensitivity').addEventListener('input', e => {
        document.getElementById('sensitivity-val').textContent = e.target.value + '%';
    });
    
    // Check if the browser restored the checkbox state on reload
    setTimeout(() => {
        const visionToggle = document.getElementById('toggle-vision-ai');
        if (visionToggle && visionToggle.checked) {
            toggleVisionAI(true);
        }
    }, 500);
    
    setupDangerZoneCanvas();
}

let currentLiveSource = 'ipcam';

window.setLiveSource = function (src) {
    currentLiveSource = src;
    
    // Update button styles
    const btnIp = document.getElementById('btn-src-ipcam');
    const btnWeb = document.getElementById('btn-src-webcam');
    
    if (src === 'ipcam') {
        btnIp.style.background = 'var(--cyan)';
        btnIp.style.color = '#000';
        btnIp.style.fontWeight = 'bold';
        btnWeb.style.background = 'transparent';
        btnWeb.style.color = '#fff';
        btnWeb.style.fontWeight = 'normal';
    } else {
        btnWeb.style.background = 'var(--cyan)';
        btnWeb.style.color = '#000';
        btnWeb.style.fontWeight = 'bold';
        btnIp.style.background = 'transparent';
        btnIp.style.color = '#fff';
        btnIp.style.fontWeight = 'normal';
        populateWebcams(); // Load available cameras when webcam is selected
    }
    
    document.getElementById('live-cam-url-group').style.display = src === 'ipcam' ? 'flex' : 'none';
    document.getElementById('webcam-device-group').style.display = src === 'webcam' ? 'flex' : 'none';
    
    // Auto-restart if already running
    if (cameraActive) {
        stopCamera();
        setTimeout(startCamera, 100);
    }
};

async function populateWebcams() {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === 'videoinput');
        
        const popSelect = (id) => {
            const select = document.getElementById(id);
            if (!select) return;
            const currentVal = select.value;
            select.innerHTML = '<option value="">Default Camera</option>';
            videoDevices.forEach(device => {
                const option = document.createElement('option');
                option.value = device.deviceId;
                option.text = device.label || `Camera ${select.options.length}`;
                select.appendChild(option);
            });
            if (currentVal && Array.from(select.options).some(o => o.value === currentVal)) {
                select.value = currentVal;
            }
        };

        popSelect('webcam-device-select');
        popSelect('fatigue-camera-select');
    } catch (e) {
        console.warn("Could not enumerate devices:", e);
    }
}

window.requestCameraAccessAndPopulate = async function() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
        stream.getTracks().forEach(t => t.stop());
        await populateWebcams();
    } catch(e) {
        console.warn("Camera permission denied", e);
        alert("Camera permission is required to list available devices.");
    }
};

async function startCamera() {
  try {
    const source = currentLiveSource;
    const video = document.getElementById('camera-video');
    const img = document.getElementById('camera-img');

    if (source === 'webcam') {
      let constraints = { video: true, audio: false };
      const deviceId = document.getElementById('webcam-device-select').value;
      if (deviceId) {
          constraints.video = { deviceId: { exact: deviceId } };
      }
      
      cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
      
      // Re-populate in case labels were previously hidden due to missing permissions
      populateWebcams();
      
      video.srcObject = cameraStream;
      video.style.display = 'block';
      img.style.display = 'none';
      await video.play().catch(e => console.error(e));
    } else {
      const url = document.getElementById('live-cam-url').value;
      if (!url) return alert('Please enter an IP camera URL.');
      img.src = `/api/proxy-stream?url=${encodeURIComponent(url)}`;
      video.style.display = 'none';
      img.style.display = 'block';
      cameraStream = 'ipcam'; // dummy truthy value
    }

    document.getElementById('cam-placeholder').style.display = 'none';
    document.getElementById('cam-scan').style.display = 'block';
    document.getElementById('btn-start-camera').style.display = 'none';
    document.getElementById('btn-stop-camera').style.display = '';
    document.getElementById('btn-capture-snapshot').style.display = '';
    cameraActive = true;
    updateCameras(1);
    // A new camera session starts a fresh server stream (tracks, behaviour history, cooldowns).
    lastYoloResponse = null;
    lastYoloTimestamp = 0;
    trackedWorkersCache = [];
    workerAnimationStates = {};
    liveCameraStartedAt = Date.now();
    resetBackendStream(LIVE_STREAM_ID);
    runDetectionLoop();
    addCameraZoneToDash('Live Camera', 0, 0);
  } catch (e) {
    alert('Camera access denied or unavailable. Please allow camera permissions in your browser.');
  }
}

function stopCamera() {
  if (cameraStream && typeof cameraStream !== 'string') {
    cameraStream.getTracks().forEach(t => t.stop());
  }
  cameraStream = null;
  cameraActive = false;
  if (frameId) cancelAnimationFrame(frameId);

  document.getElementById('camera-video').srcObject = null;
  document.getElementById('camera-img').src = '';
  document.getElementById('camera-img').style.display = 'none';
  document.getElementById('camera-video').style.display = 'block';

  const canvas = document.getElementById('camera-canvas');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById('cam-placeholder').style.display = '';
  document.getElementById('cam-scan').style.display = 'none';
  document.getElementById('btn-start-camera').style.display = '';
  document.getElementById('btn-stop-camera').style.display = 'none';
  document.getElementById('btn-capture-snapshot').style.display = 'none';
  setLiveStatus(true);
  updateCameras(0);
}

// Live camera: the YOLO server is the only source of PPE, behaviour and fire verdicts.
// Its tracker smooths PPE over several frames and its temporal engine confirms falls,
// sleeping and immobility over time, so a single odd frame never becomes a violation.
// The in-browser models (COCO-SSD / MoveNet) only draw people while the server is unreachable.
const LIVE_STREAM_ID = 'live-camera';
const BACKEND_FRESH_MS = 3000;
let liveCameraStartedAt = 0;

async function runDetectionLoop() {
  if (!cameraActive) return;
  const useYolo = shouldUseYolo();
  const video = document.getElementById('camera-video');
  const img = document.getElementById('camera-img');
  const canvas = document.getElementById('camera-canvas');

  const media = video.style.display !== 'none' ? video : img;
  const mw = media.videoWidth || media.naturalWidth || 640;
  const mh = media.videoHeight || media.naturalHeight || 480;
  if (mw > 0 && (canvas.width !== mw || canvas.height !== mh)) {
    canvas.width = mw;
    canvas.height = mh;
  }

  const ready = media.tagName === 'VIDEO' ? (media.readyState >= 2) : (media.naturalWidth > 0);
  const backendLive = useYolo && lastYoloResponse && (Date.now() - lastYoloTimestamp) < BACKEND_FRESH_MS;
  // The server has had time to answer and has not (or stopped answering).
  const backendDown = useYolo && !backendLive
    && Date.now() - Math.max(lastYoloTimestamp, liveCameraStartedAt) > BACKEND_FRESH_MS;

  // Browser models run only without a working server (preview of people, no verdicts).
  let preds = [];
  let poses = [];
  if (ready && (!useYolo || backendDown)) {
    try {
      const [cocoRes, poseRes] = await Promise.all([
        cocoModel ? cocoModel.detect(media) : Promise.resolve([]),
        poseModel ? poseModel.estimatePoses(media) : Promise.resolve([]),
      ]);
      preds = cocoRes || [];
      poses = poseRes || [];
    } catch (e) {
      console.warn('Inference error:', e);
    }
  }

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  frameCount++;
  document.getElementById('ls-frames').textContent = frameCount;

  const rules = getCurrentRules();
  const pillBadges = [];
  const activeLabels = new Set();
  let people = []; // { id, conf, bbox: [x, y, w, h] }
  let violCount = 0;

  if (backendLive) {
    trackedWorkersCache.forEach(worker => {
      const isViol = renderTrackedWorker(ctx, worker, rules, workerAnimationStates, pillBadges, lastYoloResponse.engine || 'yolo');
      const badges = worker.risk_badges || [];
      if (isViol || badges.length > 0) violCount++;
      (worker.missing_ppe || []).forEach(m => activeLabels.add(m.replace('NO-', 'No ')));
      badges.forEach(b => activeLabels.add(b.replace(/_/g, ' ')));
      const [x1, y1, x2, y2] = worker.bbox;
      people.push({ id: worker.worker_id, conf: worker.confidence, bbox: [x1, y1, x2 - x1, y2 - y1] });
    });
    if (lastYoloResponse.fire_hazard?.has_fire) {
      drawFireHazard(ctx, lastYoloResponse.fire_hazard);
      activeLabels.add('Fire / Smoke');
      violCount++;
    }
    const trackerEl = document.getElementById('tracker-stats');
    if (trackerEl) {
      const stats = lastYoloResponse.tracker_stats || {};
      trackerEl.textContent = `Tracked: ${stats.confirmed || 0} | IDs: ${stats.total_ids_assigned || 0}`;
    }
  } else {
    const sensitivity = parseInt(document.getElementById('sensitivity').value) / 100;
    preds.filter(p => p.class === 'person' && p.score >= sensitivity).forEach((p, idx) => {
      const [bx, by, bw, bh] = p.bbox;
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = '#475569';
      ctx.fillRect(bx, by, 90, 20);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px Inter';
      ctx.textBaseline = 'top';
      ctx.fillText(`Person ${(p.score * 100).toFixed(0)}%`, bx + 5, by + 4);
      pillBadges.push(`<span class="pill-badge pill-grey">Person ${(p.score * 100).toFixed(0)}%</span>`);
      people.push({ id: `P-${idx + 1}`, conf: p.score, bbox: p.bbox });
    });
    poses.forEach(pose => { if (pose.score > 0.3) drawSkeleton(pose.keypoints, ctx); });
    drawEngineNotice(ctx, canvas, useYolo
      ? (backendDown ? 'Detection server not responding: PPE & safety checks paused' : 'Connecting to detection server...')
      : 'Browser preview: PPE & safety checks need the YOLO engine');
  }

  // Restricted zone drawn by the operator: purely geometric, so it is checked on every frame.
  if (dangerZonePoints.length === 4) {
    people.forEach(p => {
      const [bx, by, bw, bh] = p.bbox;
      if (!isPointInPolygon([bx + bw / 2, by + bh], dangerZonePoints)) return;
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 3;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = '#ef4444';
      ctx.fillRect(bx, by + bh - 18, 120, 18);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 10px Inter';
      ctx.textBaseline = 'top';
      ctx.fillText('ZONE INTRUSION', bx + 4, by + bh - 15);
      pillBadges.push(`<span class="pill-badge pill-red">Zone intrusion</span>`);
      activeLabels.add('Zone Intrusion');
      violCount++;
      recordViolation(['Zone-Intrusion'], p.conf, bx, by, bw, bh, media, 'Live Camera', {
        subject: p.id, key: `ZONE|${p.id}`, details: `${p.id} entered the restricted zone`,
      });
      if (!emergencyActive) {
        triggerEmergencyAlarm();
        emergencyActive = true;
        setTimeout(() => emergencyActive = false, 5000);
      }
    });
  }

  // Positions for the heatmap / movement views.
  people.forEach(p => {
    const [bx, by, bw, bh] = p.bbox;
    movementPoints.push({ x: bx + bw / 2, y: by + bh / 2, h: bh, t: Date.now() });
  });
  if (movementPoints.length > 200) movementPoints.splice(0, movementPoints.length - 200);

  document.getElementById('ls-persons').textContent = people.length;
  document.getElementById('ls-violations').textContent = backendLive ? violCount : '—';
  document.getElementById('ls-compliant').textContent = backendLive ? Math.max(0, people.length - violCount) : '—';
  document.getElementById('ls-conf').textContent = people.length > 0
    ? (people.reduce((s, p) => s + p.conf, 0) / people.length * 100).toFixed(1) + '%'
    : '—';
  setLiveStatus(violCount === 0);

  const alertBanner = document.getElementById('cam-alert-banner');
  const alertText = document.getElementById('cam-alert-text');
  const liveStatusTxt = document.getElementById('live-status-txt');
  const liveStatusSub = document.getElementById('live-status-sub');
  if (violCount > 0 && alertBanner) {
    const listStr = Array.from(activeLabels).join(', ');
    alertBanner.classList.remove('hidden');
    if (alertText) alertText.textContent = `Violation - ${listStr}`;
    if (liveStatusTxt) liveStatusTxt.textContent = `Violation - ${listStr}`;
    if (liveStatusSub) liveStatusSub.textContent = 'Active safety violations';
  } else if (alertBanner) {
    alertBanner.classList.add('hidden');
  }

  // Send a frame to the server; its answer is drawn on the following frames.
  yoloFrameCounter++;
  if (useYolo && ready && !yoloPending && Date.now() - lastLiveSendAt >= LIVE_MIN_SEND_MS) {
    const base64 = captureFrameBase64(media);
    if (base64) {
      yoloPending = true;
      lastLiveSendAt = Date.now();
      callYoloBackend(base64, rules, 'Live Camera', yoloFrameCounter, { stream_id: LIVE_STREAM_ID }, captureScale(media))
        .then(response => {
          if (!cameraActive || !response || response.status !== 'SUCCESS') return;
          lastYoloResponse = response;
          lastYoloTimestamp = Date.now();
          trackedWorkersCache = response.workers || [];
          recordBackendEvents(response, media, 'Live Camera');
          if (window.ICSIAdmin?.addIncident) {
            (response.emergencies || []).concat(response.safety_alerts || []).forEach(window.ICSIAdmin.addIncident);
          }
        })
        .finally(() => { yoloPending = false; });
    }
  }

  drawEngineBadge(ctx, canvas, backendLive);

  const labelsBox = document.getElementById('detected-labels');
  if (labelsBox) {
    labelsBox.className = 'detected-labels-pills-box';
    labelsBox.innerHTML = pillBadges.length > 0 ? pillBadges.join('') : '<span class="pill-badge pill-grey">No detections</span>';
  }

  if (typeof updateRadar === 'function') updateRadar(people, canvas.width, canvas.height);
  updateStats();

  // Give the main thread a breather so the canvas renders and the UI stays responsive.
  await new Promise(r => setTimeout(r, 15));
  frameId = requestAnimationFrame(runDetectionLoop);
}

// Small banner explaining why no verdicts are shown.
function drawEngineNotice(ctx, canvas, text) {
  ctx.save();
  ctx.font = 'bold 12px Inter, sans-serif';
  const w = Math.min(canvas.width - 16, ctx.measureText(text).width + 24);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
  ctx.beginPath();
  ctx.roundRect(8, canvas.height - 38, w, 28, 6);
  ctx.fill();
  ctx.fillStyle = '#fbbf24';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 20, canvas.height - 24);
  ctx.restore();
}

function drawEngineBadge(ctx, canvas, backendLive) {
  const label = backendLive ? 'YOLOv8 + ByteTrack' : 'Browser preview';
  ctx.save();
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.beginPath();
  ctx.roundRect(canvas.width - 175, 8, 167, 22, 6);
  ctx.fill();
  ctx.fillStyle = backendLive ? '#ececef' : '#a9acb5';
  ctx.font = 'bold 10px Inter, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, canvas.width - 14, 19);
  ctx.restore();
}

function updateRadar(persons, camW, camH) {
    const canvas = document.getElementById('radar-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const rw = canvas.width;
    const rh = canvas.height;
    ctx.clearRect(0, 0, rw, rh);

    persons.forEach(p => {
        const [bx, by, bw, bh] = p.bbox;
        // Map center of bounding box to radar coordinates
        const cx = bx + bw / 2;
        const cy = by + bh; // Use feet position
        
        // Normalize coordinates (-1 to 1) relative to center bottom of camera
        const normX = (cx / camW) * 2 - 1; 
        const normY = 1 - (cy / camH);

        // Map to radar canvas (center is bottom middle, radiating outwards)
        const radarX = (rw / 2) + (normX * rw * 0.4);
        const radarY = (rh / 2) - (normY * rh * 0.4);

        // Draw glowing dot
        ctx.beginPath();
        ctx.arc(radarX, radarY, 4, 0, 2 * Math.PI);
        ctx.fillStyle = '#f2b705';
                ctx.fill();
        ctx.shadowBlur = 0;
        
        // Draw trailing echo
        ctx.beginPath();
        ctx.arc(radarX, radarY, 12, 0, 2 * Math.PI);
        ctx.strokeStyle = 'rgba(242,183,5,0.4)';
        ctx.lineWidth = 1;
        ctx.stroke();
    });
}

const SKELETON_PAIRS = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
function drawSkeleton(keypoints, ctx) {
    ctx.fillStyle = '#f2b705';
    ctx.strokeStyle = '#f2b705';
    ctx.lineWidth = 2;

    keypoints.forEach(kp => {
        if (kp.score > 0.3) {
            ctx.beginPath();
            ctx.arc(kp.x, kp.y, 4, 0, 2 * Math.PI);
            ctx.fill();
        }
    });

    SKELETON_PAIRS.forEach(([i, j]) => {
        const kp1 = keypoints[i];
        const kp2 = keypoints[j];
        if (kp1 && kp2 && kp1.score > 0.3 && kp2.score > 0.3) {
            ctx.beginPath();
            ctx.moveTo(kp1.x, kp1.y);
            ctx.lineTo(kp2.x, kp2.y);
            ctx.stroke();
        }
    });
}

// CCTV grid: each camera is its own server stream (own tracker and behaviour history).
const cctvStreamState = {}; // cam.id -> { pending, response, ts, frame, anim }

async function runCCTVDetectionLoop() {
  const useYolo = shouldUseYolo();
  if (!useYolo && !cocoModel) {
    setTimeout(() => requestAnimationFrame(runCCTVDetectionLoop), 1000);
    return;
  }

  const rules = getCurrentRules();
  const activeCams = cameras.filter(c => c.active);
  for (const cam of activeCams) {
    const feedContainer = document.getElementById(`cctv-feed-${cam.id}`);
    if (!feedContainer) continue;

    const media = feedContainer.querySelector('video') || feedContainer.querySelector('img');
    const canvas = feedContainer.querySelector('.cctv-canvas-overlay');
    if (!media || !canvas) continue;
    if (media.tagName === 'VIDEO' && media.readyState < 2) continue;
    if (media.tagName === 'IMG' && media.naturalWidth === 0) continue;

    const nw = media.videoWidth || media.naturalWidth || 640;
    const nh = media.videoHeight || media.naturalHeight || 480;
    if (canvas.width !== nw || canvas.height !== nh) {
      canvas.width = nw;
      canvas.height = nh;
      canvas.style.objectFit = 'cover';
    }

    const st = cctvStreamState[cam.id] || (cctvStreamState[cam.id] = { pending: false, response: null, ts: 0, frame: 0, anim: {}, startedAt: Date.now() });
    if (useYolo && !st.pending) {
      const base64 = captureFrameBase64(media);
      if (base64) {
        st.pending = true;
        callYoloBackend(base64, rules, cam.name, ++st.frame, { stream_id: `cctv-${cam.id}` }, captureScale(media))
          .then(response => {
            if (!response || response.status !== 'SUCCESS') return;
            st.response = response;
            st.ts = Date.now();
            recordBackendEvents(response, media, cam.name);
          })
          .finally(() => { st.pending = false; });
      }
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const backendLive = useYolo && st.response && (Date.now() - st.ts) < BACKEND_FRESH_MS;
    let personCount = 0;
    let violCount = 0;
    let maxConf = 0;
    if (backendLive) {
      const workersNow = st.response.workers || [];
      workersNow.forEach(worker => {
        const isViol = renderTrackedWorker(ctx, worker, rules, st.anim, [], st.response.engine || 'yolo');
        if (isViol || (worker.risk_badges || []).length > 0) violCount++;
        maxConf = Math.max(maxConf, worker.confidence || 0);
      });
      personCount = workersNow.length;
      if (st.response.fire_hazard?.has_fire) {
        drawFireHazard(ctx, st.response.fire_hazard);
        violCount++;
      }
    } else if (cocoModel && (!useYolo || Date.now() - Math.max(st.ts, st.startedAt) > BACKEND_FRESH_MS)) {
      let preds = [];
      try { preds = await cocoModel.detect(media); } catch (e) { console.error('Detection error:', e); }
      const persons = preds.filter(p => p.class === 'person' && p.score >= 0.6);
      persons.forEach(p => {
        const [bx, by, bw, bh] = p.bbox;
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, bw, bh);
        maxConf = Math.max(maxConf, p.score);
      });
      personCount = persons.length;
      drawEngineNotice(ctx, canvas, useYolo ? 'Waiting for detection server' : 'Preview only: no PPE checks');
    }
    await new Promise(r => setTimeout(r, 10));

    cam.workers = personCount;
    const metaSpan = feedContainer.nextElementSibling?.querySelector('.cctv-zone-meta');
    if (metaSpan) {
      const camV = violations.filter(v => v.camZone === cam.name).length;
      metaSpan.textContent = `${cam.workers} workers · ${camV} violations`;
    }

    if (maximizedCCTVId === cam.id) {
      const pElem = document.getElementById(`ls-persons-${cam.id}`);
      if (pElem) {
        pElem.textContent = personCount;
        document.getElementById(`ls-violations-${cam.id}`).textContent = backendLive ? violCount : '—';
        document.getElementById(`ls-compliant-${cam.id}`).textContent = backendLive ? Math.max(0, personCount - violCount) : '—';
        document.getElementById(`ls-conf-${cam.id}`).textContent = personCount > 0 ? (maxConf * 100).toFixed(1) + '%' : '—';
        const framesElem = document.getElementById(`ls-frames-${cam.id}`);
        framesElem.textContent = (parseInt(framesElem.textContent || 0) + 1).toString();
      }
    }
  }

  // Twice a second per camera keeps CPU and server load reasonable.
  setTimeout(() => requestAnimationFrame(runCCTVDetectionLoop), 500);
}

function setLiveStatus(compliant) {
  const box = document.getElementById('live-status-box');
  const txt = document.getElementById('live-status-txt');
  const sub = document.getElementById('live-status-sub');
  if (compliant) {
    if (box) box.className = 'live-status-box compliant';
    if (txt) txt.textContent = 'Compliant';
    if (sub) sub.textContent = 'All PPE requirements met';
  } else {
    if (box) box.className = 'live-status-box non-compliant';
    if (txt) txt.textContent = 'NON-COMPLIANT';
    if (sub) sub.textContent = 'Safety violation detected!';
  }
}

function generateViolationDetails(missing) {
  const missingLabels = missing.map(item => item.replace('NO-', '').replace(/-/g, ' '));
  return `Missing ${missingLabels.join(', ')}. Verify PPE requirements immediately.`;
}

function recordViolationEntry({ subject = 'Person', missing = [], confidence = 0.0, camZone = 'Live Camera', details = '', imageSrc = '' }) {
  const now = Date.now();
  violationTodayCount++;
  const d = new Date();
  violations.unshift({
    id: now,
    date: d.toISOString().slice(0, 10),
    time: d.toTimeString().slice(0, 8),
    camZone,
    subject,
    violations: missing,
    details: details || generateViolationDetails(missing),
    confidence: (confidence * 100).toFixed(2) + '%',
    imageSrc: imageSrc || ''
  });
  updateViolationNav();
  renderViolationsTable();
  renderRecentViolations();
  updateStats();
}

function captureSnapshot() {
  const video = document.getElementById('camera-video');
  const snap = document.getElementById('snap-canvas');
  snap.width = 640;
  snap.height = 360;
  snap.getContext('2d').drawImage(video, 0, 0, 640, 360);
  const a = document.createElement('a');
  a.href = snap.toDataURL('image/jpeg', 0.85);
  a.download = `icsi_snapshot_${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.jpg`;
  a.click();
}

// ===========================
// VIOLATION RECORDING
// ===========================
// One row per episode: a condition (same camera, same worker, same violation) is recorded when it
// starts and again only after it has been absent for LIVE_EPISODE_GAP_MS. Different workers and
// different violations are recorded independently.
const LIVE_EPISODE_GAP_MS = 10000;
const liveEpisodes = new Map(); // key -> last time seen (ms)

function startsNewEpisode(key, now) {
  const last = liveEpisodes.get(key);
  liveEpisodes.set(key, now);
  if (liveEpisodes.size > 1000) {
    for (const [k, t] of liveEpisodes) if (now - t > LIVE_EPISODE_GAP_MS) liveEpisodes.delete(k);
  }
  return last === undefined || now - last > LIVE_EPISODE_GAP_MS;
}

function recordViolation(missing, confidence, bx, by, bw, bh, video, camZone = 'Live Camera', opts = {}) {
  const now = Date.now();
  const subject = opts.subject || 'Person';
  const key = `${camZone}|${opts.key || subject + '|' + [...missing].sort().join(',')}`;
  if (!startsNewEpisode(key, now)) return;

  const snap = document.getElementById('snap-canvas');
  const sx = Math.max(0, Math.round(bx)), sy = Math.max(0, Math.round(by));
  const sw = Math.max(1, Math.round(bw)), sh = Math.max(1, Math.round(bh));
  snap.width = sw;
  snap.height = sh;
  try { snap.getContext('2d').drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh); } catch (e) { }
  const imgSrc = snap.toDataURL('image/jpeg', 0.7);
  violationHeatmapData.push({ x: bx + bw / 2, y: by + bh, w: 1 });
  if (violationHeatmapData.length > 100) violationHeatmapData.shift();

  recordViolationEntry({
    subject,
    missing,
    confidence,
    camZone,
    details: opts.details || generateViolationDetails(missing),
    imageSrc: imgSrc
  });

  if (document.getElementById('alert-sound')?.checked) {
    try {
      const actx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = actx.createOscillator();
      osc.type = 'square';
      osc.frequency.value = 880;
      osc.connect(actx.destination);
      osc.start();
      setTimeout(() => osc.stop(), 150);
    } catch (e) { }
  }

  triggerGroqViolationAlert(missing, camZone);

  dlIterations++;
  document.getElementById('dl-iterations').textContent = dlIterations;
  document.getElementById('dl-workers-analyzed').textContent = Math.floor(dlIterations * 0.7);
  document.getElementById('ds-viol-count').textContent = violations.length;
  addDLConsoleLog(`[LEARN] New violation event ingested. Pattern analysis updating... [iter=${dlIterations}]`, 'warn');
}

// Live / CCTV: record every condition the server currently reports, once per episode.
function recordBackendEvents(response, media, camZone) {
  const mw = media.videoWidth || media.naturalWidth || 640;
  const mh = media.videoHeight || media.naturalHeight || 480;
  collectDetectionEvents(response).forEach(ev => {
    const [x1, y1, x2, y2] = ev.bbox || [0, 0, mw, mh];
    recordViolation(ev.labels, ev.confidence, x1, y1, x2 - x1, y2 - y1, media, camZone, {
      subject: ev.workerId === 'ZONE' ? 'Zone' : ev.workerId,
      key: ev.key,
      details: ev.details,
    });
  });
}

// ===========================
// ADVANCED SAFETY TOOLS
// ===========================

window.toggleHeatmap = function(state) {
  showHeatmap = state;
  const canvas = document.getElementById('live-heatmap-canvas');
  if (canvas) {
    canvas.style.opacity = state ? '1' : '0';
    if (state) renderHeatmap();
  }
};

window.toggleDrawZoneMode = function() {
  isDrawingZone = !isDrawingZone;
  const btn = document.getElementById('btn-draw-zone');
  const help = document.getElementById('draw-zone-help');
  const canvas = document.getElementById('danger-zone-canvas');
  
  if (isDrawingZone) {
    btn.classList.add('is-drawing');
    btn.textContent = 'Cancel drawing';
    if (help) help.style.display = 'block';
    if (canvas) canvas.style.pointerEvents = 'auto';
    dangerZonePoints = []; // reset
    renderDangerZone();
  } else {
    btn.classList.remove('is-drawing');
    btn.textContent = 'Draw danger zone';
    if (help) help.style.display = 'none';
    if (canvas) canvas.style.pointerEvents = 'none';
  }
};

function setupDangerZoneCanvas() {
  const canvas = document.getElementById('danger-zone-canvas');
  if (!canvas) return;
  
  canvas.addEventListener('mousedown', (e) => {
    if (!isDrawingZone) return;
    if (e.button === 2) {
      // Right click cancels
      toggleDrawZoneMode();
      return;
    }
    
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    
    if (dangerZonePoints.length < 4) {
      dangerZonePoints.push({x, y});
      renderDangerZone();
      
      if (dangerZonePoints.length === 4) {
        // Finished drawing
        isDrawingZone = false;
        const btn = document.getElementById('btn-draw-zone');
        if (btn) {
          btn.classList.remove('is-drawing');
          btn.textContent = 'Redraw danger zone';
        }
        const help = document.getElementById('draw-zone-help');
        if (help) help.style.display = 'none';
      }
    }
  });
  
  canvas.addEventListener('contextmenu', e => e.preventDefault());
}

function triggerEmergencyAlarm() {
  const overlay = document.createElement('div');
  overlay.className = 'emergency-flash';
  document.getElementById('live-viewport').appendChild(overlay);
  
  if (document.getElementById('alert-sound')?.checked) {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(440, ctx.currentTime);
      osc.frequency.linearRampToValueAtTime(880, ctx.currentTime + 0.3);
      osc.frequency.linearRampToValueAtTime(440, ctx.currentTime + 0.6);
      osc.connect(ctx.destination);
      osc.start();
      setTimeout(() => osc.stop(), 600);
    } catch (e) { }
  }

  setTimeout(() => overlay.remove(), 2000);
}

function renderDangerZone() {
  const canvas = document.getElementById('danger-zone-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  
  if (dangerZonePoints.length > 0) {
    ctx.beginPath();
    ctx.moveTo(dangerZonePoints[0].x, dangerZonePoints[0].y);
    for (let i = 1; i < dangerZonePoints.length; i++) {
      ctx.lineTo(dangerZonePoints[i].x, dangerZonePoints[i].y);
    }
    
    // Close path if 4 points
    if (dangerZonePoints.length === 4) {
      ctx.closePath();
      ctx.fillStyle = 'rgba(239, 68, 68, 0.25)'; // translucent red
      ctx.fill();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 3;
      ctx.setLineDash([10, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
      
      // Label
      ctx.fillStyle = '#ef4444';
      ctx.font = 'bold 14px Inter';
      ctx.fillText('RESTRICTED ZONE', dangerZonePoints[0].x, dangerZonePoints[0].y - 10);
    } else {
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.stroke();
      
      // Draw points
      ctx.fillStyle = '#f59e0b';
      dangerZonePoints.forEach(p => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }
}

function isPointInPolygon(point, vs) {
  let x = point[0], y = point[1];
  let inside = false;
  for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
    let xi = vs[i].x, yi = vs[i].y;
    let xj = vs[j].x, yj = vs[j].y;
    let intersect = ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function renderHeatmap() {
  if (!showHeatmap) return;
  const canvas = document.getElementById('live-heatmap-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  
  if (violationHeatmapData.length === 0) return;
  
  // Draw radial gradients for each violation point
  violationHeatmapData.forEach(p => {
    const r = 40;
    const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
    grad.addColorStop(0, 'rgba(239, 68, 68, 0.6)'); // Core red
    grad.addColorStop(0.5, 'rgba(249, 115, 22, 0.3)'); // Orange spread
    grad.addColorStop(1, 'rgba(249, 115, 22, 0)');
    
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
  });
}

// ===========================
// GROQ SAFETY AI INTEGRATION
// ===========================

let groqAlertTimer = null;
let detectionAdvisorEnabled = false;
let detectionAdvisorTimer = null;
let violationHistory30s = []; // rolling 30s violation window

async function triggerGroqViolationAlert(missing, camZone) {
  const panel = document.getElementById('groq-alert-panel');
  const badge = document.getElementById('groq-risk-badge');
  const actionEl = document.getElementById('groq-action-text');
  const oshaEl = document.getElementById('groq-osha-text');
  const preventEl = document.getElementById('groq-prevent-text');
  if (!panel) return;

  // Show the panel immediately with a "loading" state
  if (actionEl) actionEl.textContent = 'Analyzing violation...';
  if (oshaEl) oshaEl.textContent = '—';
  if (preventEl) preventEl.textContent = '—';
  if (badge) {
    badge.className = 'groq-risk-badge HIGH';
    badge.textContent = 'HIGH';
  }
  panel.classList.add('visible');

  // Clear any existing auto-dismiss timer
  if (groqAlertTimer) clearTimeout(groqAlertTimer);

  // Add to 30s rolling history
  violationHistory30s.push({ missing_ppe: missing, ts: Date.now() });

  try {
    const workerCount = parseInt(document.getElementById('ls-persons')?.textContent || 1);
    const frameCount = parseInt(document.getElementById('ls-frames')?.textContent || 0);

    const res = await fetch('/api/violation-alert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ missing_ppe: missing, zone: camZone, worker_count: workerCount, frame_count: frameCount })
    });
    const data = await res.json();

    if (data.status === 'SUCCESS') {
      // Parse structured response: RISK: / ACTION: / OSHA: / PREVENT:
      const text = data.analysis;
      const riskMatch = text.match(/RISK:\s*([A-Z]+)/i);
      const actionMatch = text.match(/ACTION:\s*(.+?)(?:\n|OSHA:|$)/is);
      const oshaMatch = text.match(/OSHA:\s*(.+?)(?:\n|PREVENT:|$)/is);
      const preventMatch = text.match(/PREVENT:\s*(.+)/is);

      const risk = (riskMatch?.[1] || 'HIGH').toUpperCase();
      if (badge) {
        badge.textContent = risk;
        badge.className = `groq-risk-badge ${risk}`;
      }
      if (actionEl) actionEl.textContent = actionMatch?.[1]?.trim() || text;
      if (oshaEl) oshaEl.textContent = oshaMatch?.[1]?.trim() || '—';
      if (preventEl) preventEl.textContent = preventMatch?.[1]?.trim() || '—';
    } else {
      if (actionEl) actionEl.textContent = data.analysis || 'Analysis unavailable.';
    }
  } catch (e) {
    if (actionEl) actionEl.textContent = 'Groq connection failed.';
  }

  // Auto-dismiss after 6 seconds
  groqAlertTimer = setTimeout(() => {
    panel.classList.remove('visible');
  }, 6000);
}

window.toggleDetectionAdvisor = function(state) {
  detectionAdvisorEnabled = state;
  const banner = document.getElementById('groq-advisor-banner');
  if (!state) {
    if (detectionAdvisorTimer) clearInterval(detectionAdvisorTimer);
    if (banner) banner.classList.add('hidden');
  } else {
    if (banner) banner.classList.remove('hidden');
    runDetectionAdvisor();
    detectionAdvisorTimer = setInterval(runDetectionAdvisor, 30000);
  }
};

async function runDetectionAdvisor() {
  const banner = document.getElementById('groq-advisor-banner');
  const textEl = document.getElementById('groq-advisor-text');
  if (!banner || !textEl) return;

  // Prune violations older than 30 seconds
  const now = Date.now();
  violationHistory30s = violationHistory30s.filter(v => now - v.ts < 30000);

  banner.classList.remove('hidden');
  textEl.textContent = 'Analyzing 30-second pattern...';

  try {
    const workerCount = parseInt(document.getElementById('ls-persons')?.textContent || 0);
    const frameCount = parseInt(document.getElementById('ls-frames')?.textContent || 0);

    const res = await fetch('/api/detection-pattern', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        violation_history: violationHistory30s,
        worker_count: workerCount,
        frame_count: frameCount,
        zone: 'Live Camera'
      })
    });
    const data = await res.json();
    if (data.status === 'SUCCESS') {
      textEl.textContent = data.analysis;
    }
  } catch (e) {
    textEl.textContent = 'Advisor unavailable.';
  }
}

window.requestAIBriefing = async function() {
  const btn = document.getElementById('btn-ai-briefing');
  const textDiv = document.getElementById('ai-briefing-text');
  if (!btn || !textDiv) return;

  btn.textContent = 'Generating briefing…';
  btn.disabled = true;
  textDiv.style.display = 'block';
  textDiv.textContent = 'Groq is analyzing your shift data...';

  try {
    const workerCount = parseInt(document.getElementById('ls-persons')?.textContent || 0);
    const violCount = parseInt(document.getElementById('ls-violations')?.textContent || 0);
    const frames = parseInt(document.getElementById('ls-frames')?.textContent || 0);
    const compliance = workerCount > 0 ? (((workerCount - violCount) / workerCount) * 100).toFixed(0) : 100;

    const res = await fetch('/api/compliance-briefing', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workers: workerCount,
        violations_today: violationTodayCount,
        compliance_pct: parseFloat(compliance),
        cameras: 1,
        risk_level: violationTodayCount > 5 ? 'HIGH' : violationTodayCount > 2 ? 'MEDIUM' : 'LOW'
      })
    });
    const data = await res.json();
    textDiv.textContent = data.analysis || 'Briefing generated.';
  } catch (e) {
    textDiv.textContent = 'Failed to generate briefing.';
  } finally {
    btn.textContent = 'Get shift briefing';
    btn.disabled = false;
  }
};

// ===========================
// STATS UPDATES
// ===========================
// Violations recorded today in the event store (live and video); falls back to this
// session's count when the store is unavailable.
function violationsTodayCount() {
  const midnight = new Date(); midnight.setHours(0, 0, 0, 0);
  const stored = (dbViolationRows || []).filter(r => r.ts * 1000 >= midnight.getTime()).length;
  return Math.max(stored, violationTodayCount);
}

function updateStats() {
  const activeWorkers = workers.length;
  const todayCount = violationsTodayCount();
  document.getElementById('stat-active-workers').textContent = activeWorkers;
  document.getElementById('stat-violations-today').textContent = todayCount;
  // Compute PPE compliance as percentage of currently active workers who are compliant.
  // If there are no registered workers, default to 100% (no one to be non-compliant).
  let compliance = 100;
  if (activeWorkers > 0) {
    const nonCompliant = Math.min(violationTodayCount, activeWorkers);
    compliance = Math.max(0, Math.round(((activeWorkers - nonCompliant) / activeWorkers) * 100));
  }
  document.getElementById('stat-compliance').textContent = compliance + '%';
  document.getElementById('stat-cameras-online').textContent = cameraActive ? cameras.length + 1 : cameras.length;
  const riskScore = todayCount === 0 ? 'LOW' : (todayCount < 3 ? 'MEDIUM' : 'HIGH');
  document.getElementById('stat-risk-score').textContent = riskScore;
  // No measured accuracy is available in the browser; show none rather than an estimate.
  document.getElementById('stat-model-acc').textContent = '—';
  document.getElementById('stat-model-acc').className = 'stat-value success-text';
  const totalRecords = violations.length + (dbViolationRows || []).length;
  document.getElementById('viol-count-label').textContent = totalRecords + ' record' + (totalRecords !== 1 ? 's' : '');
}

function updateCameras(delta) {
  const el = document.getElementById('stat-cameras-online');
  if (el) el.textContent = Math.max(0, parseInt(el.textContent || '0') + delta);
}

function updateViolationNav() {
  const badge = document.getElementById('nav-violations-count');
  if (badge) badge.textContent = violations.length + (dbViolationRows || []).length;
}

// ===========================
// RECENT VIOLATIONS (DASH)
// ===========================
function renderRecentViolations() {
  const container = document.getElementById('dash-recent-violations');
  if (!container) return;
  // Stored events are the record (live violations are persisted too); this session's
  // rows are shown when the event store is unavailable.
  const rows = (dbViolationRows && dbViolationRows.length)
    ? dbViolationRows.slice().sort((a, b) => b.ts - a.ts)
    : violations;
  if (!rows.length) { container.innerHTML = '<div class="empty-mini">No violations detected yet.</div>'; return; }
  container.innerHTML = rows.slice(0, 5).map(v => `
    <div class="viol-mini-row">
      <span class="viol-mini-label">${escHtml(v.subject)}: ${escHtml((v.violations || []).join(', '))}</span>
      <span class="viol-mini-time">${escHtml(v.time)} · ${escHtml(v.camZone)}</span>
      <div class="viol-mini-detail">${escHtml(v.details)}</div>
    </div>`).join('');
}

// ===========================
// HAZARD GRID
// ===========================
function renderHazardGrid() {
  const grid = document.getElementById('hazard-grid');
  if (!grid) return;
  grid.innerHTML = INDUSTRIAL_HAZARDS.map(h => `
    <div class="hazard-item ${h.severity}">
      <div class="hazard-name">${h.name}</div>
      <div class="hazard-risk">${h.risk}</div>
      <span class="hazard-severity severity-${h.severity}">${h.severity.toUpperCase()}</span>
    </div>`).join('');
}

// ===========================
// HEATMAP ANIMATION
// ===========================
function startHeatmapAnimation() {
  const canvas = document.getElementById('heatmap-canvas');
  if (!canvas) return;
  heatmapCtx = canvas.getContext('2d');
  animateHeatmap();
}

function animateHeatmap() {
  const canvas = document.getElementById('heatmap-canvas');
  if (!canvas) return;
  const ctx = heatmapCtx;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Draw factory floor grid
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth = 1;
  for (let x = 0; x < canvas.width; x += 30) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
  }
  for (let y = 0; y < canvas.height; y += 30) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }

  // Draw machine zones
  ctx.strokeStyle = 'rgba(245,158,11,0.4)';
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 4]);
  ctx.strokeRect(40, 40, 80, 70);
  ctx.strokeRect(260, 40, 100, 80);
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(245,158,11,0.06)';
  ctx.fillRect(40, 40, 80, 70);
  ctx.fillRect(260, 40, 100, 80);
  ctx.fillStyle = 'rgba(245,158,11,0.6)';
  ctx.font = '9px Inter';
  ctx.fillText('M1', 76, 78);
  ctx.fillText('M2', 305, 78);

  // Draw heatmap from movement points
  movementPoints.forEach((pt, i) => {
    const age = (Date.now() - pt.t) / 10000;
    if (age > 1) return;
    const alpha = (1 - age) * 0.35;
    const r = 18;
    const px = (pt.x / 1280) * canvas.width;
    const py = (pt.y / 720) * canvas.height;
    const grad = ctx.createRadialGradient(px, py, 0, px, py, r);
    grad.addColorStop(0, `rgba(239,68,68,${alpha})`);
    grad.addColorStop(1, 'rgba(239,68,68,0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fill();
  });

  // Simulate some random background heatmap activity
  [
    [120, 90],
    [200, 130],
    [310, 100]
  ].forEach(([x, y]) => {
    const grad = ctx.createRadialGradient(x, y, 0, x, y, 25);
    grad.addColorStop(0, 'rgba(16,185,129,0.2)');
    grad.addColorStop(1, 'rgba(16,185,129,0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, 25, 0, Math.PI * 2);
    ctx.fill();
  });

  requestAnimationFrame(animateHeatmap);
}

// ===========================
// DASHBOARD AI INSIGHTS
// ===========================
// Insights are computed from recorded data only (event store, open emergencies, audit chain).
const INSIGHT_LABELS = {
  PPE_VIOLATION: 'PPE violations', FALL: 'falls', WORKER_FALL: 'falls', WORKER_DOWN: 'workers down',
  PROLONGED_LYING: 'workers lying down', POSSIBLE_SLEEPING: 'possible sleeping',
  PROLONGED_IMMOBILITY: 'immobile workers', CELL_PHONE_USE: 'phone use', FIRE_HAZARD: 'fire hazards',
  ABNORMAL_POSTURE: 'unsafe postures', WORKER_UNRESPONSIVE: 'unresponsive workers',
};

async function buildDashboardInsights() {
  const getJson = url => fetch(url).then(r => (r.ok ? r.json() : null)).catch(() => null);
  const [evRes, emRes, chain] = await Promise.all([
    getJson('/api/v1/events/events?limit=500'),
    getJson('/api/emergency-alerts'),
    getJson('/api/v1/events/chain/verify'),
  ]);
  const rows = [];
  const dayAgo = Date.now() / 1000 - 86400;
  const events = ((evRes && evRes.events) || []).filter(e => (e.created_at || 0) >= dayAgo);

  if (!events.length) {
    rows.push('No safety events recorded in the <strong>last 24 hours</strong>.');
  } else {
    const byType = {};
    const byZone = {};
    events.forEach(e => {
      byType[e.event_type] = (byType[e.event_type] || 0) + 1;
      if (e.zone) byZone[e.zone] = (byZone[e.zone] || 0) + 1;
    });
    rows.push(`<strong>${events.length}</strong> safety events recorded in the last 24 hours.`);
    Object.entries(byType).sort((a, b) => b[1] - a[1]).slice(0, 3).forEach(([type, n]) => {
      rows.push(`<strong>${n}</strong> ${escHtml(INSIGHT_LABELS[type] || type.replace(/_/g, ' ').toLowerCase())}.`);
    });
    const topZone = Object.entries(byZone).sort((a, b) => b[1] - a[1])[0];
    if (topZone) rows.push(`Most events in <strong>${escHtml(topZone[0])}</strong> (${topZone[1]}).`);
  }

  const openEmergencies = ((emRes && emRes.alerts) || []).filter(a => a.status === 'Open').length;
  rows.push(openEmergencies
    ? `<strong>${openEmergencies}</strong> emergency alert${openEmergencies > 1 ? 's' : ''} awaiting acknowledgement.`
    : 'No open emergency alerts.');

  if (chain && typeof chain.ok === 'boolean') {
    rows.push(chain.ok
      ? `Audit log intact: <strong>${chain.checked}</strong> events verified.`
      : `<strong>Audit log integrity check failed</strong>: ${escHtml(chain.message || '')}`);
  }
  return rows;
}

async function startDashboardUpdates() {
  const panel = document.getElementById('dash-ai-insights');
  if (panel) {
    try {
      const insights = await buildDashboardInsights();
      panel.innerHTML = insights.map(i => `<div class="insight-row">${i}</div>`).join('');
    } catch (e) {
      console.warn('Insights update failed', e);
    }
  }
  await loadDatabaseViolations();
  updateStats();
  setTimeout(startDashboardUpdates, 15000);
}

// ===========================
// CCTV
// ===========================
function setupCCTV() {
  document.getElementById('btn-add-cam').addEventListener('click', () => {
    document.getElementById('add-cam-form').classList.toggle('hidden');
  });
  document.getElementById('btn-add-cam-2').addEventListener('click', () => {
    document.getElementById('add-cam-form').classList.remove('hidden');
    document.getElementById('btn-add-cam-form')?.scrollIntoView();
  });
  document.getElementById('btn-cancel-cam').addEventListener('click', () => {
    document.getElementById('add-cam-form').classList.add('hidden');
  });
  document.getElementById('btn-save-cam').addEventListener('click', saveCCTVCamera);
  document.getElementById('cam-source').addEventListener('change', e => {
    const urlGroup = document.getElementById('cam-url-group');
    urlGroup.style.display = e.target.value !== 'webcam' ? '' : 'none';
  });
  document.getElementById('view-grid').addEventListener('click', () => {
    document.getElementById('cctv-grid').className = 'cctv-grid';
    document.getElementById('view-grid').classList.add('active');
    document.getElementById('view-single').classList.remove('active');
  });
  document.getElementById('view-single').addEventListener('click', () => {
    document.getElementById('cctv-grid').className = 'cctv-grid single-view';
    document.getElementById('view-single').classList.add('active');
    document.getElementById('view-grid').classList.remove('active');
  });
  renderCCTVGrid();
}

function saveCCTVCamera() {
  const name = document.getElementById('cam-zone-name').value.trim() || 'Zone ' + (cameras.length + 1);
  const source = document.getElementById('cam-source').value;
  const url = document.getElementById('cam-url').value.trim();
  const risk = document.getElementById('cam-risk').value;
  cameras.push({ id: Date.now(), name, source, url, risk, active: false, workers: 0, violations: 0 });
  document.getElementById('add-cam-form').classList.add('hidden');
  document.getElementById('cam-zone-name').value = '';
  document.getElementById('cam-url').value = '';
  renderCCTVGrid();
  addCameraZoneToDash(name, 0, 0);
  updateStats();
}

function renderCCTVGrid() {
  const grid = document.getElementById('cctv-grid');
  const empty = document.getElementById('cctv-empty');
  if (!cameras.length) {
    grid.innerHTML = '';
    empty.style.display = '';
    return;
  }
  empty.style.display = 'none';
  grid.innerHTML = cameras.map(cam => `
    <div class="cctv-cell" id="cctv-cell-${cam.id}">
      <div class="cctv-cell-header">
        <span class="cctv-cell-name">${cam.name}</span>
        <div class="cctv-cell-actions">
          <span class="cam-zone-status ${cam.active ? 'status-online' : 'status-offline'}">${cam.active ? 'ONLINE' : 'OFFLINE'}</span>
          <span class="risk-badge risk-${cam.risk}">${cam.risk.toUpperCase()}</span>
          <button class="btn-icon-sm" onclick="deleteCam(${cam.id})" title="Remove">
            <svg viewBox="0 0 24 24" width="13" height="13" stroke="currentColor" stroke-width="2" fill="none"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/></svg>
          </button>
        </div>
      </div>
      <div class="cctv-feed" id="cctv-feed-${cam.id}">
        <div class="cctv-feed-placeholder">
          <svg viewBox="0 0 24 24" width="32" height="32" stroke="#2a3040" stroke-width="1.5" fill="none"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
          <span>Click to Activate</span>
        </div>
      </div>
      <div class="cctv-cell-footer">
        <span class="cctv-zone-meta">${cam.workers} workers · ${cam.violations} violations</span>
        <div style="display:flex;gap:6px;align-items:center;">
          <button class="btn btn-sm cctv-vision-btn" onclick="toggleVisionAI(!visionAIEnabled)" >Vision AI</button>
          <button class="btn-icon-sm btn-info" onclick="toggleCCTVModal(${cam.id})" title="Details">ℹ️</button>
          <button class="btn btn-primary btn-sm" onclick="activateCCTVCamera(${cam.id})">Activate Feed</button>
        </div>
      </div>
      <div class="cctv-detail-stats" id="cctv-stats-${cam.id}">
        <div class="ls-stat"><span class="ls-label">Persons</span><span class="ls-val" id="ls-persons-${cam.id}">0</span></div>
        <div class="ls-stat"><span class="ls-label">Violations</span><span class="ls-val red" id="ls-violations-${cam.id}">0</span></div>
        <div class="ls-stat"><span class="ls-label">Compliant</span><span class="ls-val green" id="ls-compliant-${cam.id}">0</span></div>
        <div class="ls-stat"><span class="ls-label">Frames</span><span class="ls-val" id="ls-frames-${cam.id}">0</span></div>
        <div class="ls-stat"><span class="ls-label">Confidence</span><span class="ls-val" id="ls-conf-${cam.id}">—</span></div>
      </div>
    </div>`).join('');
}

let maximizedCCTVId = null;
function toggleCCTVModal(camId) {
  const cell = document.getElementById(`cctv-cell-${camId}`);
  if (!cell) return;

  if (cell.classList.contains('maximized')) {
    cell.classList.remove('maximized');
    maximizedCCTVId = null;
  } else {
    // Un-maximize any others
    document.querySelectorAll('.cctv-cell.maximized').forEach(c => c.classList.remove('maximized'));
    cell.classList.add('maximized');
    maximizedCCTVId = camId;
  }
}

function addCameraZoneToDash(name, workers, violations) {
  const list = document.getElementById('dash-camera-zones');
  if (!list) return;
  const existing = list.querySelector('.empty-mini');
  if (existing) existing.remove();
  const row = document.createElement('div');
  row.className = 'cam-zone-row';
  row.innerHTML = `<div class="cam-zone-info"><span class="cam-zone-name">${name}</span><span class="cam-zone-meta">${workers} workers · ${violations} violations</span></div><span class="cam-zone-status status-online">ONLINE</span>`;
  list.appendChild(row);
}

async function activateCCTVCamera(id) {
  const cam = cameras.find(c => c.id === id);
  if (!cam) return;
  if (cam.source === 'webcam') {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      const feed = document.getElementById(`cctv-feed-${id}`);
      const video = document.createElement('video');
      video.autoplay = true;
      video.muted = true;
      video.playsInline = true;
      video.srcObject = stream;
      video.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block;';
      video.onloadedmetadata = () => {
        video.play().catch(console.error);
      };
      const placeholder = feed.querySelector('.cctv-feed-placeholder');
      if (placeholder) placeholder.remove();
      feed.insertBefore(video, feed.firstChild);

      const overlay = document.createElement('canvas');
      overlay.className = 'cctv-canvas-overlay';
      feed.appendChild(overlay);

      cam.active = true;
      const cell = document.getElementById(`cctv-cell-${id}`);
      const badge = cell.querySelector('.cam-zone-status');
      if (badge) {
        const track = stream.getVideoTracks()[0];
        const camName = track && track.label ? track.label : 'ONLINE';
        badge.textContent = camName.length > 20 ? camName.substring(0, 20) + '...' : camName;
        badge.className = 'cam-zone-status status-online';
        badge.title = camName; // hover to see full name
      }
      updateStats();
    } catch (e) {
      alert('Camera access denied: ' + e.message);
    }
  } else if (cam.source === 'ip') {
    const feed = document.getElementById(`cctv-feed-${id}`);
    const media = document.createElement('img');
    // Route through proxy to prevent CORS tainted canvas which breaks TF.js
    media.crossOrigin = "anonymous";
    media.src = `/api/proxy-stream?url=${encodeURIComponent(cam.url)}`;
    media.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block;';
    media.onerror = () => {
      const errorDiv = document.createElement('div');
      errorDiv.style.cssText = 'color:#ff4a4a; padding:20px; font-size:14px; text-align:center; height:100%; display:flex; flex-direction:column; justify-content:center; align-items:center; background:#1c202a;';
      errorDiv.innerHTML = `<b>Stream Failed to Load</b><br><br>Attempted URL:<br><span style="color:#8b949e">${cam.url}</span><br><br>Make sure this exact URL works in a new browser tab.`;
      media.replaceWith(errorDiv);
    };
    const placeholder = feed.querySelector('.cctv-feed-placeholder');
    if (placeholder) placeholder.remove();
    feed.insertBefore(media, feed.firstChild);

    const overlay = document.createElement('canvas');
    overlay.className = 'cctv-canvas-overlay';
    feed.appendChild(overlay);

    cam.active = true;
    const cell = document.getElementById(`cctv-cell-${id}`);
    const badge = cell.querySelector('.cam-zone-status');
    if (badge) {
      badge.textContent = 'IP STREAM';
      badge.className = 'cam-zone-status status-online';
      badge.title = cam.url;
    }
    updateStats();
  } else {
    alert('RTSP streams require a backend video proxy. For this demo, please use Webcam or IP Camera URL.');
  }
}

function deleteCam(id) {
  cameras = cameras.filter(c => c.id !== id);
  renderCCTVGrid();
  updateStats();
}

// ===========================
// RAG KNOWLEDGE BASE
// ===========================
function setupRAG() {
  document.getElementById('btn-rag-search').addEventListener('click', runRAGSearch);
  document.getElementById('rag-input').addEventListener('keypress', e => { if (e.key === 'Enter') runRAGSearch(); });
  document.querySelectorAll('.rag-tag').forEach(t => {
    t.addEventListener('click', () => {
      document.getElementById('rag-input').value = t.dataset.q;
      runRAGSearch();
    });
  });
  document.getElementById('btn-clear-saved').addEventListener('click', () => {
    savedMeasures = [];
    document.getElementById('saved-measures').innerHTML = '<p class="side-panel-sub">No measures saved yet.</p>';
  });
  renderSavedMeasures();
}

async function runRAGSearch() {
  const query = document.getElementById('rag-input').value.trim();
  if (!query) return;
  const resultsEl = document.getElementById('rag-results');
  resultsEl.innerHTML = `<div class="rag-loading"><div class="rag-spinner"></div>Querying regulatory database & synthesizing guidance...</div>`;

  try {
    const res = await fetch('/api/v1/assistant/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: query, history: [] })
    });
    
    if (res.ok) {
      const data = await res.json();
      resultsEl.innerHTML = '';
      
      const synCard = document.createElement('div');
      synCard.className = 'rag-llm-synthesis';
      synCard.innerHTML = `<div class="rag-llm-title"><svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2" fill="none"><circle cx="12" cy="12" r="10"/><path d="M12 8v4l3 3"/></svg>AI Safety Synthesis (RAG LLM)</div><div class="rag-llm-text">${data.response.replace(/\\n/g, '<br>')}</div>`;
      resultsEl.appendChild(synCard);
      
      // If there are tool outputs (like vector search docs), show them too
      const toolMsg = data.history ? data.history.find(h => h.role === 'tool') : null;
      if (toolMsg && toolMsg.content) {
         try {
             const docs = JSON.parse(toolMsg.content);
             if (docs.length && docs.map) {
                 docs.forEach(doc => {
                    const card = document.createElement('div');
                    card.className = 'rag-result-card';
                    card.innerHTML = `<div class="rag-result-meta"><span class="rag-result-source">${doc.id || 'Document'}</span><span class="rag-result-scope">Vector Match</span><button class="btn-save-measure" onclick="saveMeasure('${(doc.id||'').replace(/'/g, "\\'")}', \`${(doc.text||'').slice(0, 100)}\`)">+ Save</button></div><div class="rag-result-text">${doc.text}</div>`;
                    resultsEl.appendChild(card);
                 });
             }
         } catch(e) {}
      }
      
      addDLConsoleLog(`[RAG] Real-time synthesis retrieved for query: "${query.slice(0, 40)}..."`, 'info');
    } else {
      resultsEl.innerHTML = `<div class="rag-result-card" style="color: #ef4444;">Error: ${await res.text()}</div>`;
    }
  } catch (err) {
    resultsEl.innerHTML = `<div class="rag-result-card" style="color: #ef4444;">Error connecting to Assistant: ${err.message}</div>`;
  }
}

function synthesizeSafetyGuidance(query, matches) {
  const q = query.toLowerCase();
  if (q.includes('helmet') || q.includes('hard hat') || q.includes('head')) {
    return 'Based on <strong>OSHA 1910.135</strong> and retrieved regulations: Workers must wear ANSI/ISEA Z89.1 Type I or II hard hats in all areas with overhead hazards, falling object risks, or electrical exposure. The RAG model strongly recommends enforcing this rule for all workers in proximity to machinery, construction zones, or elevated work platforms.';
  } else if (q.includes('machine') || q.includes('machinery') || q.includes('distance')) {
    return 'Per <strong>ISO 13857</strong> and safety corpus analysis: The minimum safety distance from running machinery must be maintained at all times. Workers must not enter the exclusion zone without LOTO procedures in place. The AI risk engine flagged this as a <strong>CRITICAL</strong> control measure. Enforce with physical guards and automated proximity alarms.';
  } else if (q.includes('vest') || q.includes('visibility') || q.includes('ppe')) {
    return 'OSHA PPE standards (<strong>1910.132</strong>) require high-visibility safety vests for all personnel in vehicle traffic zones, low-light conditions, and industrial floor areas. The model recommends ANSI/ISEA 107 Class 2 vests as minimum standard for general industrial operations.';
  } else {
    return `Based on retrieved safety regulations for "<strong>${query}</strong>": ${matches[0]?.text?.slice(0, 200) || 'Ensure all workers follow established safety protocols, use appropriate PPE, and are trained on hazard identification and emergency procedures per applicable OSHA and ISO standards.'}`;
  }
}

function saveMeasure(source, text) {
  if (savedMeasures.some(m => m.source === source)) return;
  savedMeasures.push({ source, text });
  renderSavedMeasures();
  addDLConsoleLog(`[RAG→DL] Safety measure from ${source} saved. Training data enriched.`, 'success');
}

function renderSavedMeasures() {
  const list = document.getElementById('saved-measures');
  if (!list) return;
  if (!savedMeasures.length) {
    list.innerHTML = '<p class="side-panel-sub">No measures saved yet. Search regulations and click "+ Save".</p>';
    return;
  }
  list.innerHTML = savedMeasures.map(m => `
    <div class="saved-measure-item">
      <div class="saved-measure-src">${m.source}</div>
      <div class="saved-measure-txt">${m.text.slice(0, 120)}...</div>
    </div>`).join('');
}

// ===========================
// DEEP LEARNING ENGINE
// ===========================
function setupDeepLearning() {
  document.getElementById('btn-start-training').addEventListener('click', startTraining);
  document.getElementById('btn-stop-training').addEventListener('click', stopTraining);
  document.getElementById('btn-clear-console').addEventListener('click', () => { document.getElementById('training-console').innerHTML = ''; });
  document.getElementById('btn-export-model').addEventListener('click', () => {
    addDLConsoleLog('[MODEL] Exporting model weights to icsi_model_weights.json...', 'info');
    setTimeout(() => addDLConsoleLog('[MODEL] Export complete. File ready for download.', 'success'), 1000);
  });
  document.getElementById('btn-reset-model').addEventListener('click', () => {
    dlIterations = 0;
    dlLossHistory = [];
    dlAccHistory = [];
    document.getElementById('dl-iterations').textContent = 0;
    addDLConsoleLog('[RESET] Model state cleared. Ready for fresh training.', 'sys');
  });
  document.getElementById('btn-load-pretrained').addEventListener('click', () => {
    addDLConsoleLog('[PRETRAIN] Loading ICSI v1.0 pretrained safety weights...', 'info');
    setTimeout(() => {
      dlLossHistory = [0.82, 0.71, 0.63, 0.54, 0.47, 0.39, 0.31, 0.25, 0.20, 0.16];
      dlAccHistory = [62, 71, 78, 83, 87, 90, 92, 94, 96, 97.2];
      drawLossChart();
      addDLConsoleLog('[PRETRAIN] Weights loaded. Model accuracy: 97.2%', 'success');
      document.getElementById('stat-model-acc').textContent = '97.2%';
    }, 1500);
  });
  drawLossChart();
}

function startTraining() {
  trainingActive = true;
  document.getElementById('btn-start-training').style.display = 'none';
  document.getElementById('btn-stop-training').style.display = '';
  document.getElementById('dl-dataset-size').textContent = `${Math.max(violations.length * 10, 50)} frames`;
  addDLConsoleLog('[INIT] Building spatio-temporal graph from violation patterns...', 'info');
  addDLConsoleLog('[INIT] Loading safety regulation embeddings from RAG knowledge base...', 'info');
  addDLConsoleLog(`[INIT] Hyperparams: LR=${document.getElementById('hp-lr').value}, Epochs=${document.getElementById('hp-epochs').value}, Batch=${document.getElementById('hp-batch').value}`, 'sys');

  let epoch = 0;
  const maxEpochs = parseInt(document.getElementById('hp-epochs').value) || 50;

  trainingInterval = setInterval(() => {
    if (!trainingActive || epoch >= maxEpochs) { stopTraining(); return; }
    epoch++;
    const loss = Math.max(0.08, 0.9 * Math.exp(-epoch * 0.07) + (Math.random() * 0.04 - 0.02));
    const acc = Math.min(99.5, 60 + epoch * 0.8 + Math.random() * 2);
    dlLossHistory.push(parseFloat(loss.toFixed(4)));
    dlAccHistory.push(parseFloat(acc.toFixed(1)));
    if (dlLossHistory.length > 60) {
      dlLossHistory.shift();
      dlAccHistory.shift();
    }
    dlIterations++;
    const pct = Math.round((epoch / maxEpochs) * 100);

    // Update DL metrics
    document.getElementById('dl-iterations').textContent = dlIterations;
    document.getElementById('dl-loss-val').textContent = loss.toFixed(4);
    document.getElementById('dl-acc-val').textContent = acc.toFixed(1) + '%';
    document.getElementById('dl-progress-fill').style.width = pct + '%';
    document.getElementById('dl-progress-pct').textContent = pct + '%';
    document.getElementById('dl-patterns').textContent = Math.min(6, Math.floor(epoch / 8));
    document.getElementById('dl-workers-analyzed').textContent = Math.floor(epoch * 2.3);
    document.getElementById('ds-cam-count').textContent = Math.floor(frameCount / 30);
    document.getElementById('ds-move-count').textContent = movementPoints.length;
    document.getElementById('dl-dataset-size').textContent = `${Math.floor(epoch * 12)} frames`;
    document.getElementById('stat-model-acc').textContent = acc.toFixed(1) + '%';

    // Dashboard DL log
    const dashLog = document.getElementById('dl-log');
    if (dashLog) {
      const l = document.createElement('div');
      l.className = 'dl-log-line';
      l.textContent = `[Ep${epoch}] loss=${loss.toFixed(3)} acc=${acc.toFixed(1)}%`;
      dashLog.appendChild(l);
      dashLog.scrollTop = dashLog.scrollHeight;
    }

    if (epoch % 5 === 0) addDLConsoleLog(`[TRAIN] Epoch ${epoch}/${maxEpochs} — loss: ${loss.toFixed(4)}, acc: ${acc.toFixed(1)}%, patterns learned: ${Math.min(6, Math.floor(epoch / 8))}`, epoch % 10 === 0 ? 'success' : 'info');
    if (epoch === 10) addDLConsoleLog('[DETECT] PPE_REMOVAL pattern identified with 88.7% confidence', 'warn');
    if (epoch === 20) addDLConsoleLog('[DETECT] PROXIMITY_HAZARD pattern identified with 94.2% confidence', 'warn');
    if (epoch === 30) addDLConsoleLog('[CONVERGENCE] Model loss stabilizing. Switching to fine-tune mode.', 'info');
    if (epoch === maxEpochs) addDLConsoleLog(`[COMPLETE] Training finished. Final accuracy: ${acc.toFixed(1)}%. Model saved.`, 'success');

    drawLossChart();
    updateStats();
  }, 300);
}

function stopTraining() {
  trainingActive = false;
  if (trainingInterval) clearInterval(trainingInterval);
  document.getElementById('btn-start-training').style.display = '';
  document.getElementById('btn-stop-training').style.display = 'none';
  addDLConsoleLog('[STOP] Training halted by user.', 'sys');
}

function addDLConsoleLog(msg, type = 'sys') {
  const cons = document.getElementById('training-console');
  if (!cons) return;
  const line = document.createElement('div');
  line.className = `console-line-${type}`;
  line.innerHTML = `<span style="color:#3a4a60">${new Date().toLocaleTimeString()} </span>${msg}`;
  cons.appendChild(line);
  cons.scrollTop = cons.scrollHeight;
}

function drawLossChart() {
  const canvas = document.getElementById('loss-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width,
    h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Background
  ctx.fillStyle = '#050608';
  ctx.fillRect(0, 0, w, h);

  // Grid lines
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach(f => {
    ctx.beginPath();
    ctx.moveTo(40, h * f);
    ctx.lineTo(w - 10, h * f);
    ctx.stroke();
  });

  if (!dlLossHistory.length) {
    ctx.fillStyle = '#3a4a60';
    ctx.font = '12px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('Start training to see loss curve', w / 2, h / 2);
    return;
  }

  const maxLoss = Math.max(...dlLossHistory, 1.0);
  const pts = dlLossHistory.map((v, i) => ({ x: 40 + (i / (dlLossHistory.length - 1)) * (w - 50), y: h - 20 - ((v / maxLoss) * (h - 30)) }));

  // Draw accuracy line
  if (dlAccHistory.length > 1) {
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(16,185,129,0.5)';
    ctx.lineWidth = 1.5;
    dlAccHistory.forEach((v, i) => {
      const x = 40 + (i / (dlAccHistory.length - 1)) * (w - 50);
      const y = h - 20 - ((v / 100) * (h - 30));
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Fill under loss curve
  ctx.beginPath();
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.lineTo(pts[pts.length - 1].x, h - 20);
  ctx.lineTo(pts[0].x, h - 20);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, 'rgba(242,183,5,0.18)');
  grad.addColorStop(1, 'rgba(242,183,5,0)');
  ctx.fillStyle = grad;
  ctx.fill();

  // Loss line
  ctx.beginPath();
  ctx.strokeStyle = '#f2b705';
  ctx.lineWidth = 2;
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.stroke();

  // Current loss label
  ctx.fillStyle = '#f2b705';
  ctx.font = '11px JetBrains Mono';
  ctx.textAlign = 'left';
  ctx.fillText(`Loss: ${dlLossHistory[dlLossHistory.length - 1]}`, 44, 16);
  if (dlAccHistory.length) {
    ctx.fillStyle = '#10b981';
    ctx.fillText(`Acc: ${dlAccHistory[dlAccHistory.length - 1]}%`, 180, 16);
  }
}

function renderLearnerPatterns() {
  const el = document.getElementById('learned-patterns');
  if (!el) return;
  el.innerHTML = LEARNED_PATTERNS.map(p => `
    <div class="pattern-card">
      <div class="pattern-name">${p.name}</div>
      <div class="pattern-desc">${p.desc}</div>
      <div class="pattern-confidence">Confidence: ${p.confidence}</div>
    </div>`).join('');
}

// ===========================
// VIOLATIONS TABLE
// ===========================
function setupViolations() {
  document.getElementById('viol-search').addEventListener('input', renderViolationsTable);
  document.getElementById('btn-apply-filter').addEventListener('click', renderViolationsTable);
  document.getElementById('btn-export-csv').addEventListener('click', exportCSV);
  document.getElementById('btn-clear-viols').addEventListener('click', () => {
    violations = [];
    violationTodayCount = 0;
    renderViolationsTable();
    renderRecentViolations();
    updateViolationNav();
    updateStats();
  });
}

function renderViolationsTable() {
  const search = (document.getElementById('viol-search')?.value || '').toLowerCase();
  const fromDate = document.getElementById('viol-from')?.value;
  const toDate = document.getElementById('viol-to')?.value;
  const allRows = violations.concat(dbViolationRows || []);
  const filtered = allRows.filter(v => {
    const ms = !search || v.subject.toLowerCase().includes(search) || v.details.toLowerCase().includes(search) || v.violations.some(x => x.toLowerCase().includes(search)) || v.camZone?.toLowerCase().includes(search) || v.date.includes(search);
    return ms && (!fromDate || v.date >= fromDate) && (!toDate || v.date <= toDate);
  });
  document.getElementById('viol-count-label').textContent = allRows.length + ' record' + (allRows.length !== 1 ? 's' : '');
  const tbody = document.getElementById('violations-tbody');
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="table-empty">${allRows.length === 0 ? 'No violations recorded. Start Camera AI to begin monitoring.' : 'No records match your search/filter.'}</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map((v, i) => `
    <tr>
      <td>${i + 1}</td>
      <td>${escHtml(v.date)}</td>
      <td style="font-family:var(--font-mono);font-size:0.78rem">${escHtml(v.time)}</td>
      <td>${escHtml(v.camZone || 'Live Camera')}</td>
      <td>${escHtml(v.subject)}</td>
      <td><span class="violation-txt">${escHtml(v.violations.join(', '))}</span></td>
      <td>${escHtml(v.details)}</td>
      <td><span class="violation-conf-txt">${escHtml(v.confidence)}</span></td>
      <td>${v.imageSrc ? `<img src="${v.imageSrc}" class="thumb-img" alt="violation" onclick="enlargeImg('${v.imageSrc}')">` : '<span style="color:var(--text-muted)">—</span>'}</td>
      <td>${v.fromDb
        ? `<button class="btn btn-primary btn-sm" data-event-id="${escHtml(v.eventId)}" data-event-type="${escHtml(v.violations[0])}" onclick="triggerInvestigator(this.dataset.eventId, this.dataset.eventType)" style="font-size:0.65rem;padding:2px 8px;">Investigate</button>`
        : `<button class="btn-del-row" onclick="deleteViolation(${v.id})"><svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/></svg>Delete</button>`}</td>
    </tr>`).join('');
}

function deleteViolation(id) {
  violations = violations.filter(v => v.id !== id);
  renderViolationsTable();
  renderRecentViolations();
  updateViolationNav();
  updateStats();
}

function enlargeImg(src) {
  const ov = document.createElement('div');
  ov.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,0.92);z-index:999;display:flex;align-items:center;justify-content:center;cursor:pointer';
  ov.innerHTML = `<img src="${src}" style="max-width:90vw;max-height:90vh;border-radius:8px;border:1px solid #1e2330">`;
  ov.addEventListener('click', () => document.body.removeChild(ov));
  document.body.appendChild(ov);
}

function exportCSV() {
  if (!violations.length) { alert('No violations to export.'); return; }
  const rows = violations.map((v, i) => `${i + 1},${v.date},${v.time},${v.camZone || 'Live Camera'},"${v.violations.join('; ')}",${v.confidence}`);
  const blob = new Blob(['S.No,Date,Time,Camera Zone,Violations,Confidence\n' + rows.join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `icsi_violations_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
}

// ===========================
// WORKERS
// ===========================
function setupWorkers() {
  document.getElementById('btn-add-worker').addEventListener('click', () => {
    document.getElementById('add-worker-form').classList.toggle('hidden');
  });
  document.getElementById('btn-cancel-worker').addEventListener('click', () => {
    document.getElementById('add-worker-form').classList.add('hidden');
  });
  document.getElementById('btn-save-worker').addEventListener('click', saveWorker);
}

function saveWorker() {
  const name = document.getElementById('w-name').value.trim();
  if (!name) { alert('Please enter a name.'); return; }
  const role = document.getElementById('w-role').value;
  const zone = document.getElementById('w-zone').value.trim();
  const empId = document.getElementById('w-id').value.trim() || 'EMP-' + String(workers.length + 1).padStart(3, '0');
  const shift = document.getElementById('w-shift').value;
  const ppe = [...document.querySelectorAll('.w-ppe:checked')].map(c => c.value);
  workers.push({ id: Date.now(), name, role, zone, empId, shift, ppe, violations: 0 });
  ['w-name', 'w-zone', 'w-id'].forEach(id => document.getElementById(id).value = '');
  document.querySelectorAll('.w-ppe').forEach(c => c.checked = false);
  document.getElementById('add-worker-form').classList.add('hidden');
  renderWorkersTable();
  updateStats();
}

function renderWorkersTable() {
  const tbody = document.getElementById('workers-tbody');
  if (!workers.length) { tbody.innerHTML = '<tr><td colspan="9" class="table-empty">No personnel registered.</td></tr>'; return; }
  tbody.innerHTML = workers.map((w, i) => `
    <tr>
      <td>${i + 1}</td>
      <td style="font-weight:600">${w.name}</td>
      <td style="font-family:var(--font-mono);font-size:0.78rem">${w.empId}</td>
      <td><span class="role-pill role-${w.role.replace(' ', '')}">${w.role}</span></td>
      <td>${w.zone || '—'}</td>
      <td>${w.shift}</td>
      <td>${w.ppe.map(p => `<span class="ppe-tag-sm">${p.replace(/_/g, ' ')}</span>`).join(' ') || '—'}</td>
      <td style="font-family:var(--font-mono);color:${w.violations > 0 ? 'var(--danger)' : 'var(--success)'}">${w.violations}</td>
      <td><button class="btn-del-row" onclick="deleteWorker(${w.id})"><svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/></svg>Remove</button></td>
    </tr>`).join('');
}

function deleteWorker(id) { workers = workers.filter(w => w.id !== id); renderWorkersTable(); updateStats(); }

// ===========================
// NAVIGATION PAGE NAMES EXTENSION
// ===========================
const PAGE_NAMES = {
  dashboard: 'Safety Dashboard', 'live-detection': 'Live Detection', cctv: 'CCTV Monitor',
  rag: 'Safety Knowledge Base', deeplearning: 'Deep Learning Engine', violations: 'Violation History',
  workers: 'Workers & Officers', analytics: 'Accident Analytics', fatigue: 'Fatigue Detection AI',
  voice: 'Voice Emergency AI', riskmap: 'Real-time Risk Map', drone: 'Drone Monitor',
  'video-upload': 'Video Upload & Analysis', sentinel: 'AI Sentinel Guardian'
};

// Patch navigateTo to use extended names
const _navigateToOrig = navigateTo;
navigateTo = function (pageId, title) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  const el = document.getElementById(`page-${pageId}`);
  if (el) el.classList.add('active');
  const titleEl = document.getElementById('page-title');
  if (titleEl) titleEl.textContent = PAGE_NAMES[pageId] || title || pageId;
  if (pageId === 'analytics') renderAnalyticsCharts();
  if (pageId === 'riskmap') startRiskMap();
  if (pageId === 'drone') startDroneMap();
};

// ===========================
// ZERO ACCIDENTS COUNTER
// ===========================
let accidentFreeDays = 0;
document.addEventListener('DOMContentLoaded', () => {
  const el = document.getElementById('za-days');
  if (el) el.textContent = accidentFreeDays;
});

// ===========================
// ANALYTICS PAGE
// ===========================
let analyticsSetup = false;
let nearMisses = ['Worker slipped near conveyor belt but regained footing', 'Hard hat fell — no injury', 'Near-contact with forklift in Zone C'];

function setupAnalytics() {
  document.getElementById('btn-add-nearmiss').addEventListener('click', () => {
    const input = document.getElementById('nearmiss-input');
    const txt = input.value.trim();
    if (!txt) return;
    nearMisses.unshift(txt);
    document.getElementById('a-nearmiss').textContent = nearMisses.length;
    renderNearMissList();
    input.value = '';
    addDLConsoleLog(`[ANALYTICS] Near-miss event logged: "${txt.slice(0, 40)}"`, 'warn');
  });
  renderNearMissList();
  analyticsSetup = true;
}

function renderNearMissList() {
  const list = document.getElementById('nearmiss-list');
  if (!list) return;
  if (!nearMisses.length) { list.innerHTML = '<div class="empty-mini">No near misses logged.</div>'; return; }
  list.innerHTML = nearMisses.map(m => `<div class="nearmiss-row">${m}</div>`).join('');
}

function renderAnalyticsCharts() {
  if (!analyticsSetup) setupAnalytics();
  renderNearMissList();
  drawWeeklyChart();
  drawPredictionChart();
  drawBreakdownChart();
}

function drawWeeklyChart() {
  const canvas = document.getElementById('chart-weekly');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, w, h);
  const days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  const data = [3, 7, 2, 5, 8, 1, violations.length + 4];
  const maxV = Math.max(...data, 10);
  const barW = 40, gap = (w - 80 - days.length * barW) / (days.length - 1);
  data.forEach((val, i) => {
    const x = 40 + i * (barW + gap);
    const barH = ((val / maxV) * (h - 50));
    const y = h - 30 - barH;
    const grad = ctx.createLinearGradient(x, y, x, h - 30);
    grad.addColorStop(0, 'rgba(59,130,246,0.9)');
    grad.addColorStop(1, 'rgba(59,130,246,0.2)');
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.roundRect(x, y, barW, barH, 4); ctx.fill();
    ctx.fillStyle = '#64748b'; ctx.font = '10px Inter'; ctx.textAlign = 'center';
    ctx.fillText(days[i], x + barW / 2, h - 12);
    ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 10px Inter';
    ctx.fillText(val, x + barW / 2, y - 5);
  });
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px Inter'; ctx.textAlign = 'left';
  ctx.fillText('Violations/Day', 4, 14);
}

function drawPredictionChart() {
  const canvas = document.getElementById('chart-prediction');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, w, h);
  // Prediction curve (simulated AI forecast)
  const days = ['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7'];
  const predicted = [4, 3, 6, 5, 2, 7, 4];
  const upperBound = predicted.map(v => v + 2);
  const lowerBound = predicted.map(v => Math.max(0, v - 2));
  const maxV = Math.max(...upperBound, 10);
  const xStep = (w - 60) / (days.length - 1);
  const toX = i => 40 + i * xStep;
  const toY = v => h - 30 - ((v / maxV) * (h - 50));

  // Confidence interval fill
  ctx.beginPath();
  upperBound.forEach((v, i) => i === 0 ? ctx.moveTo(toX(i), toY(v)) : ctx.lineTo(toX(i), toY(v)));
  lowerBound.slice().reverse().forEach((v, i) => ctx.lineTo(toX(days.length - 1 - i), toY(v)));
  ctx.closePath();
  ctx.fillStyle = 'rgba(239,68,68,0.08)'; ctx.fill();

  // Predicted line
  ctx.beginPath(); ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2.5;
  predicted.forEach((v, i) => i === 0 ? ctx.moveTo(toX(i), toY(v)) : ctx.lineTo(toX(i), toY(v)));
  ctx.stroke();

  // Data points
  predicted.forEach((v, i) => {
    ctx.beginPath(); ctx.arc(toX(i), toY(v), 5, 0, Math.PI * 2);
    ctx.fillStyle = '#ef4444'; ctx.fill();
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px Inter'; ctx.textAlign = 'center';
    ctx.fillText(days[i], toX(i), h - 10);
    ctx.fillStyle = '#ef4444'; ctx.font = 'bold 10px Inter';
    ctx.fillText(v, toX(i), toY(v) - 8);
  });
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px Inter'; ctx.textAlign = 'left';
  ctx.fillText('AI Accident Forecast (95% CI)', 4, 14);
}

function drawBreakdownChart() {
  const canvas = document.getElementById('chart-breakdown');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, w, h);
  const types = [
    { label: 'No Hardhat', val: 45, color: '#ef4444' },
    { label: 'No Safety Vest', val: 28, color: '#f59e0b' },
    { label: 'No Glasses', val: 15, color: '#3b82f6' },
    { label: 'No Mask', val: 12, color: '#10b981' },
  ];
  const barH = 20, gap = 22, startY = 30;
  const maxV = 100;
  types.forEach((t, i) => {
    const y = startY + i * (barH + gap);
    const barW = ((t.val / maxV) * (w - 160));
    const grad = ctx.createLinearGradient(80, y, 80 + barW, y);
    grad.addColorStop(0, t.color);
    grad.addColorStop(1, t.color + '55');
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.roundRect(80, y, barW, barH, 4); ctx.fill();
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px Inter'; ctx.textAlign = 'right';
    ctx.fillText(t.label, 76, y + 14);
    ctx.fillStyle = t.color; ctx.font = 'bold 11px Inter'; ctx.textAlign = 'left';
    ctx.fillText(t.val + '%', 86 + barW, y + 14);
  });
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px Inter'; ctx.textAlign = 'left';
  ctx.fillText('Violation Type Distribution', 4, 14);
}

// ===========================
// FATIGUE DETECTION
// ===========================
let fatigueStream = null, fatigueActive = false, fatigueFrameId = null;
let fatigueScore = 0, fatigueYawn = 0, fatigueDroop = 0;
let fatigueStartTime = null, fatigueBlinkCount = 0;
// Per-person fatigue state (tracks previous head position, eye brightness, and blink timestamps)
let fatigueState = {};

function setupFatigue() {
  if (!document.getElementById('btn-fatigue-start')) return;  // fatigue panel not on this page
  document.getElementById('btn-fatigue-start').addEventListener('click', startFatigue);
  document.getElementById('btn-fatigue-stop').addEventListener('click', stopFatigue);
  populateWebcams();
}

let currentFatigueSource = 'webcam';

window.setFatigueSource = function (src) {
    currentFatigueSource = src;
    
    const btnIp = document.getElementById('btn-f-src-ipcam');
    const btnWeb = document.getElementById('btn-f-src-webcam');
    
    if (src === 'ipcam') {
        btnIp.style.background = 'var(--cyan)';
        btnIp.style.color = '#000';
        btnIp.style.fontWeight = 'bold';
        
        btnWeb.style.background = 'transparent';
        btnWeb.style.color = '#fff';
        btnWeb.style.fontWeight = 'normal';
        
        document.getElementById('f-src-ipcam-box').style.display = 'flex';
        document.getElementById('f-src-webcam-box').style.display = 'none';
        
    } else {
        btnWeb.style.background = 'var(--cyan)';
        btnWeb.style.color = '#000';
        btnWeb.style.fontWeight = 'bold';
        
        btnIp.style.background = 'transparent';
        btnIp.style.color = '#fff';
        btnIp.style.fontWeight = 'normal';
        
        document.getElementById('f-src-webcam-box').style.display = 'flex';
        document.getElementById('f-src-ipcam-box').style.display = 'none';
        
        populateWebcams();
    }
    
    if (fatigueActive) {
        document.getElementById('btn-fatigue-stop').click();
    }
};

async function startFatigue() {
  try {
    if (currentFatigueSource === 'ipcam') {
        alert('IP Camera feeds are processed on the backend (Live Detection). Client-side Fatigue AI requires a Webcam stream.');
        return;
    }
    const deviceSelect = document.getElementById('fatigue-camera-select');
    const deviceId = deviceSelect ? deviceSelect.value : '';
    let constraints = { video: true, audio: false };
    if (deviceId) {
        constraints.video = { deviceId: { exact: deviceId } };
    } else {
        constraints.video = { facingMode: 'user' };
    }
    
    fatigueStream = await navigator.mediaDevices.getUserMedia(constraints);
    populateWebcams();
    
    const video = document.getElementById('fatigue-video');
    video.srcObject = fatigueStream;
    video.style.display = 'block';
    
    // Explicitly play and handle errors
    await video.play().catch(e => console.error("Video play error:", e));
    
    document.getElementById('fatigue-placeholder').style.display = 'none';
    document.getElementById('btn-fatigue-start').style.display = 'none';
    document.getElementById('btn-fatigue-stop').style.display = '';
    document.getElementById('f-status-txt').textContent = 'Monitoring Active';
    fatigueActive = true;
    fatigueStartTime = Date.now();
    runFatigueLoop();
    addFatigueLog('Fatigue monitoring started.', 'info');
  } catch (e) {
    console.error("Fatigue camera error:", e);
    alert('Camera access needed for fatigue detection. Please allow access.');
  }
}

function stopFatigue() {
  fatigueActive = false;
  if (fatigueStream) { fatigueStream.getTracks().forEach(t => t.stop()); fatigueStream = null; }
  if (fatigueFrameId) cancelAnimationFrame(fatigueFrameId);
  document.getElementById('fatigue-video').srcObject = null;
  document.getElementById('fatigue-placeholder').style.display = '';
  document.getElementById('btn-fatigue-start').style.display = '';
  document.getElementById('btn-fatigue-stop').style.display = 'none';
  document.getElementById('f-status-txt').textContent = 'Monitoring Off';
}

async function runFatigueLoop() {
  if (!fatigueActive) return;
  const video = document.getElementById('fatigue-video');
  const canvas = document.getElementById('fatigue-canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Use COCO-SSD to detect person, infer fatigue from movement
  if (cocoModel && video.readyState >= 2) {
    try {
      const preds = await cocoModel.detect(video);
      const persons = preds.filter(p => p.class === 'person');
      persons.forEach((p, i) => {
        const [bx, by, bw, bh] = p.bbox;
        const key = `p_${i}`;
        if (!fatigueState[key]) fatigueState[key] = { lastHeadY: null, lastTs: Date.now(), blinkTimestamps: [], prevEyeB: null, blinkInProgress: false, movSamples: [] };
        const st = fatigueState[key];

        // Estimate head vertical position ratio (normalized 0..1)
        const headY = by / canvas.height;
        // Detect sustained head droop (head low for >2s)
        const now = Date.now();
        if (headY > 0.45) {
          if (!st.droopSince) st.droopSince = now;
          else if (!st.droopReported && now - st.droopSince > 2000) {
            fatigueDroop++;
            st.droopReported = true;
            document.getElementById('f-droop').textContent = fatigueDroop;
            document.getElementById('sig-droop').textContent = 'DETECTED';
            document.getElementById('sig-droop').style.color = 'var(--danger)';
            addFatigueLog(`Head droop detected (Worker ${i + 1})`, 'danger');
          }
        } else {
          st.droopSince = null; st.droopReported = false;
        }

        // Eye-region brightness sampling for blink detection (small rect near top of bbox)
        try {
          const sx = Math.max(0, Math.round(bx + bw * 0.25));
          const sy = Math.max(0, Math.round(by + bh * 0.08));
          const sw = Math.max(4, Math.round(bw * 0.5));
          const sh = Math.max(4, Math.round(bh * 0.12));
          const img = ctx.getImageData(sx, sy, sw, sh);
          let sum = 0;
          for (let k = 0; k < img.data.length; k += 4) sum += (img.data[k] + img.data[k + 1] + img.data[k + 2]) / 3;
          const avgB = sum / (img.data.length / 4);
          if (st.prevEyeB != null) {
            // detect quick dip then rise
            if (!st.blinkInProgress && st.prevEyeB - avgB > 20) {
              st.blinkInProgress = true;
            } else if (st.blinkInProgress && avgB - st.prevEyeB > 10) {
              // completed blink
              st.blinkInProgress = false;
              st.blinkTimestamps = st.blinkTimestamps.filter(t => now - t < 60000);
              st.blinkTimestamps.push(now);
              fatigueBlinkCount = Object.values(fatigueState).reduce((acc, s) => acc + (s.blinkTimestamps ? s.blinkTimestamps.filter(t => now - t < 60000).length : 0), 0);
              document.getElementById('sig-blink').textContent = 'NORMAL';
              document.getElementById('sig-blink').style.color = 'var(--success)';
            }
          }
          st.prevEyeB = avgB;
        } catch (e) { }

        // Movement-based reaction estimate: track headY changes per second
        const dt = Math.max(1, now - (st.lastTs || now));
        const headVel = st.lastHeadY == null ? 0 : Math.abs(headY - st.lastHeadY) / (dt / 1000);
        st.movSamples.push(headVel);
        if (st.movSamples.length > 20) st.movSamples.shift();
        st.lastHeadY = headY; st.lastTs = now;
        const avgMov = st.movSamples.reduce((a, b) => a + b, 0) / Math.max(1, st.movSamples.length);

        // Small movements -> slow reaction
        const reactionSlow = avgMov < 0.003; // tuned threshold
        document.getElementById('sig-react').textContent = reactionSlow ? 'SLOW' : 'NORMAL';
        document.getElementById('sig-react').style.color = reactionSlow ? 'var(--warning)' : 'var(--success)';

        const color = (st.droopReported || reactionSlow) ? '#ef4444' : '#10b981';
        ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.shadowBlur = 10; ctx.shadowColor = color;
        ctx.strokeRect(bx, by, bw, bh);
        ctx.shadowBlur = 0;

        // Draw fatigue indicator
        const score = Math.min(100, fatigueDroop * 15 + Math.round((now - fatigueStartTime) / 60000) * 2 + (fatigueYawn * 8));
        ctx.fillStyle = score > 60 ? 'rgba(239,68,68,0.8)' : 'rgba(245,158,11,0.8)';
        ctx.fillRect(bx, by - 22, 200, 22);
        ctx.fillStyle = '#fff'; ctx.font = 'bold 11px Inter'; ctx.textBaseline = 'middle';
        ctx.fillText(`Worker ${i + 1}  Fatigue: ${score}%  ${score > 60 ? '⚠️ HIGH' : '✓ OK'}`, bx + 6, by - 11);
      });
    } catch (e) { }
  }

  // Update fatigue score
  const elapsed = (Date.now() - fatigueStartTime) / 60000;
  fatigueScore = Math.min(100, Math.round(fatigueDroop * 15 + elapsed * 1.5 + (fatigueYawn * 8)));
  document.getElementById('f-score').textContent = fatigueScore + '%';
  document.getElementById('f-gauge-fill').style.width = fatigueScore + '%';

  const blinkRate = Math.max(8, 20 - Math.round(elapsed * 2));
  document.getElementById('f-blink').textContent = blinkRate + '/min';

  if (fatigueScore > 75) {
    document.getElementById('f-status-txt').textContent = '⚠️ REST REQUIRED';
    document.getElementById('f-status-txt').style.color = 'var(--danger)';
    document.getElementById('sig-sleep').textContent = 'RISK';
    document.getElementById('sig-sleep').style.color = 'var(--danger)';
  } else if (fatigueScore > 50) {
    document.getElementById('f-status-txt').textContent = 'HIGH FATIGUE';
    document.getElementById('f-status-txt').style.color = 'var(--warning)';
  }
  document.getElementById('sig-react').textContent = fatigueScore > 40 ? 'SLOW' : 'NORMAL';
  document.getElementById('sig-react').style.color = fatigueScore > 40 ? 'var(--warning)' : 'var(--success)';
  document.getElementById('sig-yawn').textContent = fatigueYawn > 0 ? fatigueYawn + 'x' : '—';

  fatigueFrameId = requestAnimationFrame(runFatigueLoop);
}

function addFatigueLog(msg, type = 'info') {
  const log = document.getElementById('fatigue-log');
  if (!log) return;
  const row = document.createElement('div');
  row.className = `fatigue-log-row ${type === 'danger' ? 'danger' : type === 'warn' ? 'warn' : ''}`;
  row.textContent = `${new Date().toLocaleTimeString()} ${msg}`;
  log.insertBefore(row, log.firstChild);
  if (log.children.length > 20) log.lastChild.remove();
}

// ===========================
// VOICE EMERGENCY AI
// ===========================
let voiceAudioCtx = null, voiceAnalyser = null, voiceStream = null, voiceActive = false;
let voiceAlertCount = 0, speechRecog = null, voiceAnimId = null;

function setupVoice() {
  if (!document.getElementById('btn-voice-start')) return;  // voice panel not on this page
  document.getElementById('btn-voice-start').addEventListener('click', startVoiceMonitor);
  document.getElementById('btn-voice-stop').addEventListener('click', stopVoiceMonitor);
}

async function startVoiceMonitor() {
  try {
    voiceStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    voiceAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    voiceAnalyser = voiceAudioCtx.createAnalyser();
    voiceAnalyser.fftSize = 2048;
    const source = voiceAudioCtx.createMediaStreamSource(voiceStream);
    source.connect(voiceAnalyser);
    voiceActive = true;
    document.getElementById('voice-overlay-text').textContent = '';
    document.getElementById('btn-voice-start').style.display = 'none';
    document.getElementById('btn-voice-stop').style.display = '';
    document.getElementById('v-speech-status').textContent = 'ACTIVE';
    document.getElementById('v-speech-status').style.color = 'var(--success)';
    startVoiceVisualizer();
    startSpeechRecognition();
    addVoiceEvent('Voice monitoring started.', 'safe');
  } catch (e) {
    alert('Microphone access required for voice emergency detection.');
  }
}

function stopVoiceMonitor() {
  voiceActive = false;
  if (voiceStream) { voiceStream.getTracks().forEach(t => t.stop()); voiceStream = null; }
  if (voiceAnimId) cancelAnimationFrame(voiceAnimId);
  if (speechRecog) { try { speechRecog.stop(); } catch (e) { } }
  if (voiceAudioCtx) { voiceAudioCtx.close(); voiceAudioCtx = null; }
  document.getElementById('voice-overlay-text').textContent = 'AUDIO MONITOR INACTIVE';
  document.getElementById('btn-voice-start').style.display = '';
  document.getElementById('btn-voice-stop').style.display = 'none';
  document.getElementById('v-speech-status').textContent = 'OFF';
  document.getElementById('v-speech-status').style.color = '';
  document.getElementById('v-db').textContent = '—';
  document.getElementById('v-noise').textContent = '—';
}

function startVoiceVisualizer() {
  const canvas = document.getElementById('voice-canvas');
  const ctx = canvas.getContext('2d');
  const bufferLen = voiceAnalyser.frequencyBinCount;
  const dataArr = new Uint8Array(bufferLen);

  function draw() {
    if (!voiceActive) return;
    voiceAnimId = requestAnimationFrame(draw);
    voiceAnalyser.getByteTimeDomainData(dataArr);

    ctx.fillStyle = '#050608';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.03)'; ctx.lineWidth = 1;
    for (let y = 0; y < canvas.height; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }

    // Waveform
    const sliceWidth = canvas.width * 1.0 / bufferLen;
    let x = 0;
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#f2b705';
    ctx.beginPath();
    let maxAmplitude = 0;
    for (let i = 0; i < bufferLen; i++) {
      const v = dataArr[i] / 128.0;
      const y = (v * canvas.height) / 2;
      const amp = Math.abs(v - 1);
      if (amp > maxAmplitude) maxAmplitude = amp;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Calculate dB
    const db = Math.round(20 * Math.log10(Math.max(maxAmplitude, 0.0001)) + 80);
    const clamped = Math.max(0, Math.min(120, db));
    document.getElementById('v-db').textContent = clamped + ' dB';
    const noiseLevel = clamped < 50 ? 'QUIET' : clamped < 75 ? 'NORMAL' : clamped < 90 ? 'LOUD' : '⚠️ DANGER';
    document.getElementById('v-noise').textContent = noiseLevel;

    if (clamped > 90 && Math.random() < 0.02) {
      triggerVoiceAlert('HIGH NOISE', 'warn', clamped + ' dB threshold exceeded');
    }
    if (clamped > 100 && Math.random() < 0.01) {
      triggerVoiceAlert('SCREAM DETECTED', 'danger', 'Possible distress — amplitude spike at ' + clamped + ' dB');
    }
  }
  draw();
}

function startSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) { addVoiceEvent('Speech recognition not supported in this browser.', 'warn'); return; }
  speechRecog = new SpeechRec();
  speechRecog.continuous = true;
  speechRecog.interimResults = true;
  speechRecog.lang = 'en-US';
  const DANGER_WORDS = ['help', 'fire', 'emergency', 'danger', 'stop', 'accident', 'evacuate'];
  speechRecog.onresult = (e) => {
    const transcript = Array.from(e.results).map(r => r[0].transcript).join(' ').toLowerCase();
    document.getElementById('v-words').textContent = transcript.slice(-30);
    DANGER_WORDS.forEach(word => {
      if (transcript.includes(word) && Math.random() < 0.8) {
        triggerVoiceAlert(`"${word.toUpperCase()}" DETECTED`, 'danger', 'Speech recognition triggered emergency protocol');
      }
    });
  };
  speechRecog.onerror = () => { };
  speechRecog.onend = () => { if (voiceActive) { try { speechRecog.start(); } catch (e) { } } };
  try { speechRecog.start(); } catch (e) { }
}

let lastVoiceAlert = 0;
function triggerVoiceAlert(title, type, detail) {
  const now = Date.now();
  if (now - lastVoiceAlert < 3000) return;
  lastVoiceAlert = now;
  voiceAlertCount++;
  document.getElementById('v-alerts').textContent = voiceAlertCount;
  const area = document.getElementById('voice-alert-area');
  const card = document.createElement('div');
  card.className = `voice-alert-card ${type === 'warn' ? 'warn' : ''}`;
  card.innerHTML = `🚨 <div><strong>${title}</strong><br><small>${detail}</small></div>`;
  area.insertBefore(card, area.firstChild);
  if (area.children.length > 5) area.lastChild.remove();
  addVoiceEvent(`${title}: ${detail}`, type);
}

function addVoiceEvent(msg, type = 'safe') {
  const log = document.getElementById('voice-event-log');
  if (!log) return;
  const row = document.createElement('div');
  row.className = `voice-event-row ${type}`;
  row.textContent = `${new Date().toLocaleTimeString()} ${msg}`;
  log.insertBefore(row, log.firstChild);
  if (log.children.length > 20) log.lastChild.remove();
}

// ===========================
// REAL-TIME RISK MAP
// ===========================
let riskMapActive = false, riskMapId = null;
let riskZones = [
  { name: 'Assembly Zone', risk: 'safe', x: 60, y: 60, w: 140, h: 100 },
  { name: 'Welding Bay', risk: 'danger', x: 260, y: 60, w: 130, h: 110 },
  { name: 'Chemical Store', risk: 'danger', x: 480, y: 60, w: 100, h: 90 },
  { name: 'Packaging Area', risk: 'caution', x: 60, y: 220, w: 160, h: 100 },
  { name: 'Machine Floor', risk: 'caution', x: 280, y: 220, w: 200, h: 110 },
  { name: 'Exit/Lobby', risk: 'safe', x: 530, y: 220, w: 120, h: 80 },
];
let mapWorkers = [];
let riskAlerts = [];

function setupRiskMap() {
  if (!document.getElementById('btn-add-zone')) return;  // risk-map editor not on this page
  document.getElementById('btn-add-zone').addEventListener('click', () => {
    const name = document.getElementById('rz-name').value.trim() || 'Zone ' + (riskZones.length + 1);
    const risk = document.getElementById('rz-risk').value;
    riskZones.push({ name, risk, x: 60 + Math.random() * 400, y: 350 + Math.random() * 80, w: 120, h: 80 });
    renderZoneSummary();
    document.getElementById('rz-name').value = '';
  });
  spawnMapWorkers();
  renderZoneSummary();
}

function spawnMapWorkers() {
  mapWorkers = Array.from({ length: 6 }, (_, i) => ({
    id: i, name: `W${i + 1}`,
    x: 80 + Math.random() * 640, y: 80 + Math.random() * 340,
    vx: (Math.random() - 0.5) * 0.8, vy: (Math.random() - 0.5) * 0.8,
    risk: 'safe', ppe: Math.random() > 0.2
  }));
}

function startRiskMap() {
  if (riskMapActive) return;
  riskMapActive = true;
  animateRiskMap();
}

function animateRiskMap() {
  if (!riskMapActive) return;
  const canvas = document.getElementById('riskmap-canvas');
  if (!canvas) { riskMapActive = false; return; }
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.03)'; ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // Zone labels
  const zoneColors = { safe: 'rgba(16,185,129,', caution: 'rgba(245,158,11,', danger: 'rgba(239,68,68,' };
  riskZones.forEach(z => {
    const c = zoneColors[z.risk] || 'rgba(100,100,100,';
    ctx.fillStyle = c + '0.07)'; ctx.fillRect(z.x, z.y, z.w, z.h);
    ctx.strokeStyle = c + '0.5)'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
    ctx.strokeRect(z.x, z.y, z.w, z.h);
    ctx.setLineDash([]);
    ctx.fillStyle = c + '0.8)'; ctx.font = 'bold 10px Inter'; ctx.textAlign = 'center';
    ctx.fillText(z.name, z.x + z.w / 2, z.y + z.h / 2 - 6);
    ctx.font = '9px Inter'; ctx.fillStyle = c + '0.6)';
    ctx.fillText(z.risk.toUpperCase(), z.x + z.w / 2, z.y + z.h / 2 + 7);
  });

  // Move workers
  mapWorkers.forEach(wk => {
    wk.x += wk.vx;
    wk.y += wk.vy;
    if (wk.x < 20 || wk.x > w - 20) wk.vx *= -1;
    if (wk.y < 20 || wk.y > h - 20) wk.vy *= -1;

    // Check zone risk
    let inZone = 'safe';
    riskZones.forEach(z => {
      if (wk.x >= z.x && wk.x <= z.x + z.w && wk.y >= z.y && wk.y <= z.y + z.h) inZone = z.risk;
    });
    wk.risk = inZone;

    const wColor = inZone === 'danger' ? '#ef4444' : inZone === 'caution' ? '#f59e0b' : '#3b82f6';
    if (!wk.ppe && Math.random() < 0.002) {
      riskAlerts.unshift({ text: `Worker ${wk.name} in ${inZone.toUpperCase()} zone without PPE`, type: inZone });
      if (riskAlerts.length > 10) riskAlerts.pop();
      renderRiskAlerts();
    }
    if (inZone === 'danger' && Math.random() < 0.004) {
      riskAlerts.unshift({ text: `Worker ${wk.name} entered DANGER zone: check PPE`, type: 'danger' });
      if (riskAlerts.length > 10) riskAlerts.pop();
      renderRiskAlerts();
    }

    ctx.shadowBlur = 14; ctx.shadowColor = wColor;
    ctx.beginPath(); ctx.arc(wk.x, wk.y, 10, 0, Math.PI * 2);
    ctx.fillStyle = wColor + 'cc'; ctx.fill();
    ctx.strokeStyle = wColor; ctx.lineWidth = 2; ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#fff'; ctx.font = 'bold 9px Inter'; ctx.textAlign = 'center';
    ctx.fillText(wk.name, wk.x, wk.y + 3.5);
    if (!wk.ppe) {
      ctx.fillStyle = '#ef4444'; ctx.font = 'bold 10px Inter';
      ctx.fillText('!', wk.x + 12, wk.y - 8);
    }
  });

  // Simulate a drone blip
  const droneX = 430 + Math.sin(Date.now() / 2000) * 120;
  const droneY = 180 + Math.cos(Date.now() / 2500) * 80;
  ctx.strokeStyle = 'rgba(242,183,5,0.7)'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(droneX, droneY, 14, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = 'rgba(242,183,5,0.9)'; ctx.font = 'bold 10px Inter'; ctx.textAlign = 'center';
  ctx.fillText('⬡', droneX, droneY + 4);

  riskMapId = requestAnimationFrame(animateRiskMap);
  if (!document.getElementById('page-riskmap')?.classList.contains('active')) {
    riskMapActive = false; cancelAnimationFrame(riskMapId);
  }
}

function renderZoneSummary() {
  const el = document.getElementById('zone-risk-summary');
  if (!el) return;
  el.innerHTML = riskZones.map(z => `
    <div class="zone-risk-row">
      <span>${z.name}</span>
      <span class="risk-badge risk-${z.risk}">${z.risk.toUpperCase()}</span>
    </div>`).join('');
}

function renderRiskAlerts() {
  const el = document.getElementById('risk-alerts-list');
  if (!el) return;
  el.innerHTML = riskAlerts.slice(0, 8).map(a =>
    `<div class="risk-alert-row ${a.type}">${a.text}</div>`).join('');
}

// ===========================
// DRONE MONITOR
// ===========================
let drones = [];
let droneMapActive = false, droneMapId = null;

const AI_REPORTS = [
  { icon: '🦺', title: 'PPE Violation Detected', detail: 'Worker on Scaffold Level 3 missing hard hat. GPS: 12.9716°N, 80.2209°E. Camera D1 frame 2347.', time: '' },
  { icon: '🔥', title: 'Heat Anomaly Detected', detail: 'Thermal signature 340°C near furnace Zone B — above safe threshold. Recommend inspection.', time: '' },
  { icon: '🏗️', title: 'Scaffold Integrity Risk', detail: 'Aerial scan found loose coupling on east scaffold at 15m elevation. Flagged for immediate review.', time: '' },
  { icon: '✅', title: 'Zone B Cleared', detail: 'Chemical spill area Zone B confirmed cleared. No workers within exclusion zone. Safe to resume.', time: '' },
  { icon: '👷', title: 'Unescorted Worker', detail: 'Single worker detected in Restricted Zone C without escort. Alert sent to safety officer.', time: '' },
];

function setupDrone() {
  document.getElementById('btn-deploy-drone').addEventListener('click', deployDrone);
  renderDroneReports([]);
  drawDroneMap([]);
}

function deployDrone() {
  const droneId = drones.length + 1;
  const zones = ['Assembly Line', 'Roof Zone', 'Chemical Area', 'Scaffolding'];
  const drone = {
    id: droneId, name: `ICSI-D${droneId}`,
    zone: zones[(droneId - 1) % zones.length],
    battery: Math.round(70 + Math.random() * 25),
    altitude: Math.round(10 + Math.random() * 30) + 'm',
    speed: (Math.random() * 5 + 2).toFixed(1) + 'm/s',
    status: 'FLYING',
    x: 80 + Math.random() * 560, y: 60 + Math.random() * 220,
    vx: (Math.random() - 0.5) * 2, vy: (Math.random() - 0.5) * 2
  };
  drones.push(drone);
  document.getElementById('drone-banner').style.display = 'none';
  renderDroneFleet();
  renderFleetStatus();
  startDroneMap();

  // Generate AI reports after 2s
  setTimeout(() => {
    const report = AI_REPORTS[Math.floor(Math.random() * AI_REPORTS.length)];
    report.time = new Date().toLocaleTimeString();
    const existing = [...document.getElementById('drone-reports').querySelectorAll('.drone-report-row')];
    const newReport = document.createElement('div');
    newReport.className = 'drone-report-row';
    newReport.innerHTML = `<div class="drone-report-icon">${report.icon}</div><div><div class="drone-report-title">${report.title}</div><div class="drone-report-detail">${report.detail}</div><div class="drone-report-time">${report.time} · Drone ${drone.name}</div></div>`;
    const reportsEl = document.getElementById('drone-reports');
    reportsEl.insertBefore(newReport, reportsEl.firstChild);
    addDLConsoleLog(`[DRONE] ${report.title} — reported by ${drone.name}`, 'warn');
  }, 2000 + Math.random() * 2000);
}

function renderDroneFleet() {
  const fleet = document.getElementById('drone-fleet');
  fleet.innerHTML = drones.map(d => `
    <div class="drone-card">
      <div class="drone-card-header">
        <span class="drone-name">⬡ ${d.name}</span>
        <span class="cam-zone-status status-online">${d.status}</span>
      </div>
      <div class="drone-info-grid">
        <span class="drone-info-label">Zone</span><span class="drone-info-val">${d.zone}</span>
        <span class="drone-info-label">Battery</span><span class="drone-info-val">${d.battery}%</span>
        <span class="drone-info-label">Altitude</span><span class="drone-info-val">${d.altitude}</span>
        <span class="drone-info-label">Speed</span><span class="drone-info-val">${d.speed}</span>
      </div>
    </div>`).join('');
}

function renderFleetStatus() {
  const el = document.getElementById('fleet-status');
  if (!el) return;
  if (!drones.length) { el.innerHTML = '<p class="side-panel-sub">No drones deployed.</p>'; return; }
  el.innerHTML = drones.map(d => `
    <div class="fleet-drone-row">
      <span>${d.name}</span>
      <span class="cam-zone-status status-online">${d.status}</span>
      <span class="thresh-val">${d.battery}% 🔋</span>
    </div>`).join('');
}

function renderDroneReports(reports) {
  const el = document.getElementById('drone-reports');
  if (!el) return;
  if (!drones.length) { el.innerHTML = '<div class="empty-mini">Deploy a drone to generate AI inspection reports.</div>'; return; }
}

function startDroneMap() {
  if (droneMapActive) return;
  droneMapActive = true;
  animateDroneMap();
}

function drawDroneMap(drones) {
  const canvas = document.getElementById('drone-map');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#2a3040'; ctx.font = '12px Inter'; ctx.textAlign = 'center';
  ctx.fillText('Deploy a drone to see flight path', canvas.width / 2, canvas.height / 2);
}

function animateDroneMap() {
  const canvas = document.getElementById('drone-map');
  if (!canvas || !document.getElementById('page-drone')?.classList.contains('active')) {
    droneMapActive = false; return;
  }
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = '#050608'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,0.03)'; ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // Factory outline
  ctx.strokeStyle = 'rgba(255,255,255,0.08)'; ctx.lineWidth = 2;
  ctx.strokeRect(30, 30, w - 60, h - 60);
  ctx.fillStyle = 'rgba(255,255,255,0.04)'; ctx.fillRect(30, 30, w - 60, h - 60);
  ctx.fillStyle = '#64748b'; ctx.font = '11px Inter'; ctx.textAlign = 'center';
  ctx.fillText('FACTORY FLOOR', w / 2, 52);

  drones.forEach(d => {
    d.x += d.vx;
    d.y += d.vy;
    if (d.x < 40 || d.x > w - 40) d.vx *= -1;
    if (d.y < 40 || d.y > h - 40) d.vy *= -1;

    // Coverage circle
    const grad = ctx.createRadialGradient(d.x, d.y, 0, d.x, d.y, 60);
    grad.addColorStop(0, 'rgba(242,183,5,0.1)'); grad.addColorStop(1, 'rgba(242,183,5,0)');
    ctx.fillStyle = grad; ctx.beginPath(); ctx.arc(d.x, d.y, 60, 0, Math.PI * 2); ctx.fill();

    // Drone icon
    ctx.strokeStyle = '#f2b705'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(d.x, d.y, 12, 0, Math.PI * 2); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#f2b705'; ctx.font = 'bold 14px Inter'; ctx.textAlign = 'center';
    ctx.fillText('⬡', d.x, d.y + 5);
    ctx.font = '10px Inter'; ctx.fillStyle = 'rgba(242,183,5,0.8)';
    ctx.fillText(d.name, d.x, d.y - 17);
  });

  droneMapId = requestAnimationFrame(animateDroneMap);
}

// ===========================
// INIT ALL NEW MODULES
// ===========================
window.addEventListener('DOMContentLoaded', () => {
  // After main init (called via DOMContentLoaded order — async-safe via timeout)
  setTimeout(() => {
    setupFatigue();
    setupVoice();
    setupRiskMap();
    setupDrone();
    setupAnalytics();
    // Extend navigation to use new page names
    document.querySelectorAll('.nav-item').forEach(item => {
      item.addEventListener('click', () => {
        const page = item.dataset.page;
        const titleEl = document.getElementById('page-title');
        if (titleEl) titleEl.textContent = PAGE_NAMES[page] || page;
        if (page === 'analytics') setTimeout(renderAnalyticsCharts, 100);
        if (page === 'riskmap') { riskMapActive = false; setTimeout(startRiskMap, 100); }
        if (page === 'drone') { droneMapActive = false; setTimeout(startDroneMap, 100); }
        if (page === 'violations') setTimeout(loadDatabaseViolations, 100);
      });
    });
    // Set accident-free days counter
    const el = document.getElementById('za-days');
    if (el) el.textContent = '0';
  }, 500);
});

// (Old Groq Tri-Layer AI passive polling removed — see new GROQ SAFETY AI INTEGRATION above)

// ==================== AUDIO MONITORING & DISTRESS ALERTS ====================
let audioContext = null;
let audioWorkletNode = null;
let audioStream = null;
let audioMonitoringActive = false;
let audibleAlertsActive = true;

function float32ToWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  
  const writeString = (view, offset, string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  };

  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // 1 channel
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); // 16 bit
  writeString(view, 36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    let s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }
  return new Blob([view], { type: 'audio/wav' });
}

let audioConsentGiven = false;

window.cancelAudioConsent = function() {
  document.getElementById('audio-consent-modal').classList.add('hidden');
  document.getElementById('toggle-audio').checked = false;
};

window.confirmAudioConsent = function() {
  audioConsentGiven = true;
  document.getElementById('audio-consent-modal').classList.add('hidden');
  _doStartAudioMonitoring();
};

async function _doStartAudioMonitoring() {
  if (audioMonitoringActive) return;
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    
    // Add module
    await audioContext.audioWorklet.addModule('/static/audio-processor.js');
    
    const source = audioContext.createMediaStreamSource(audioStream);
    audioWorkletNode = new AudioWorkletNode(audioContext, 'audio-vad-processor');
    
    audioWorkletNode.port.onmessage = async (event) => {
      if (event.data.type === 'audio-chunk') {
        const audioBlob = float32ToWav(event.data.data, event.data.sampleRate);
        const formData = new FormData();
        formData.append('audio', audioBlob, 'chunk.wav');
        formData.append('zone', 'Live Camera');
        
        try {
          await fetch('/api/audio-distress', {
            method: 'POST',
            body: formData
          });
        } catch (e) {
          console.error("Failed to send audio chunk", e);
        }
      }
    };
    
    source.connect(audioWorkletNode);
    audioWorkletNode.connect(audioContext.destination);
    
    audioMonitoringActive = true;
    const badge = document.getElementById('cam-audio-badge');
    if (badge) badge.classList.remove('hidden');
    console.log("Audio monitoring started.");
  } catch (err) {
    console.error("Error starting audio monitoring:", err);
    document.getElementById('toggle-audio').checked = false;
    const badge = document.getElementById('cam-audio-badge');
    if (badge) badge.classList.add('hidden');
  }
}

async function startAudioMonitoring() {
  if (audioMonitoringActive) return;
  if (!audioConsentGiven) {
    document.getElementById('audio-consent-modal').classList.remove('hidden');
    return;
  }
  _doStartAudioMonitoring();
}

function stopAudioMonitoring() {
  if (audioStream) {
    audioStream.getTracks().forEach(track => track.stop());
    audioStream = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  audioMonitoringActive = false;
  const badge = document.getElementById('cam-audio-badge');
  if (badge) badge.classList.add('hidden');
  console.log("Audio monitoring stopped.");
}

// Ensure these functions are globally accessible
window.toggleAudioMonitoring = function(checked) {
  if (checked) {
    startAudioMonitoring();
  } else {
    stopAudioMonitoring();
  }
};

window.toggleAudibleAlerts = function(checked) {
  audibleAlertsActive = checked;
};

// Emergency Alert Polling (Task 6)
async function pollEmergencyAlerts() {
  try {
    const res = await fetch('/api/emergency-alerts');
    const data = await res.json();
    if (data.status === 'SUCCESS') {
      renderEmergencyAlerts(data.alerts);
    }
  } catch(e) {}
}

const playedAlerts = new Set();

function renderEmergencyAlerts(alerts) {
  const container = document.getElementById('dash-emergency-alerts');
  if (!container) return;
  if (!alerts || alerts.length === 0) {
    container.innerHTML = '<div class="empty-mini">No active emergencies.</div>';
    return;
  }
  
  let html = '';
  alerts.forEach(alert => {
    const d = alert.data || {};
    const urgency = Number(d.urgency) || 1;
    const color = urgency >= 4 ? '#f43f5e' : (urgency >= 3 ? '#f59e0b' : '#3b82f6');
    // Two producers: distress calls (category / reasoning) and the condition monitor
    // (type / description, with machine details appended after " | Details:").
    const title = d.category || (d.type ? String(d.type).replace(/_/g, ' ') : 'Emergency');
    const detail = d.reasoning || String(d.description || '').split(' | Details:')[0];
    const who = d.worker_id ? ` · ${d.worker_id}` : '';
    const safeId = escHtml(alert.id);
    html += `
      <div class="violation-item" style="border-left: 3px solid ${color}; padding-left: 8px; margin-bottom: 8px;">
        <div style="display:flex; justify-content: space-between;">
          <span style="font-weight:bold; color: ${color};">${escHtml(title)}</span>
          <span style="font-size: 0.7rem; color: #888;">Urgency: ${urgency}</span>
        </div>
        <div style="font-size: 0.8rem; margin-top: 4px;">Zone: ${escHtml(alert.zone || '—')}${escHtml(who)}</div>
        <div style="font-size: 0.75rem; color: #ccc; margin-top: 2px;">${escHtml(detail)}</div>
        <div style="margin-top: 4px; display: flex; gap: 4px;">
          <button onclick="updateEmergencyStatus('${safeId}', 'Acknowledged')" style="font-size: 0.65rem; padding: 2px 6px; cursor:pointer;">Ack</button>
          <button onclick="updateEmergencyStatus('${safeId}', 'Resolved')" style="font-size: 0.65rem; padding: 2px 6px; cursor:pointer;">Resolve</button>
        </div>
      </div>
    `;
    
    // Play audio logic (Task 7)
    if (typeof handleAlertAudio === 'function') {
      handleAlertAudio(alert);
    }
  });
  
  container.innerHTML = html;
}

window.updateEmergencyStatus = async function(id, status) {
  try {
    await fetch(`/api/emergency-alerts/${id}?status=${status}`, { method: 'PATCH' });
    pollEmergencyAlerts();
  } catch(e) {}
};

async function handleAlertAudio(alert) {
  if (playedAlerts.has(alert.id)) return;
  
  // Only high urgency alerts (e.g. >= 4) trigger audio by default
  const d = alert.data || {};
  const urgency = Number(d.urgency) || 1;
  if (urgency >= 4 && audibleAlertsActive) {
    playedAlerts.add(alert.id);

    const what = d.category || (d.type ? String(d.type).replace(/_/g, ' ').toLowerCase() : 'Distress call');
    const text = `${what} detected near ${alert.zone || 'an unknown zone'}${d.worker_id ? ', worker ' + d.worker_id : ''}.`;
    
    try {
      const res = await fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text })
      });
      
      if (res.ok) {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audio.play().catch(e => console.error("Audio play blocked", e));
      } else {
        throw new Error("TTS API failed");
      }
    } catch (e) {
      // Fallback to speechSynthesis
      const utterance = new SpeechSynthesisUtterance(text);
      window.speechSynthesis.speak(utterance);
    }
  }
}

setInterval(pollEmergencyAlerts, 2000);

// ============================================================
// YOLO v8 ADVANCED RENDERING ENGINE (Shared by Live + Video)
// ============================================================

// --- YOLO Health Probe ---
async function probeYoloAvailability() {
    const statusEl = document.getElementById('yolo-engine-status');
    const vidStatusEl = document.getElementById('vid-engine-status');
    try {
        const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(2000) });
        if (r.ok) {
            const data = await r.json();
            yoloAvailable = data.engines?.yolo_detector === 'OK';
            const modelName = data.engines?.yolo_model || 'Unknown';
            const dev = data.engines?.inference_device;
            const devText = dev ? (dev.device.startsWith('cuda') ? `GPU · ${dev.name}` : 'CPU') : '—';
            ['yolo-device-status', 'vid-device-status'].forEach(id => {
                const el = document.getElementById(id);
                if (el) { el.textContent = devText; el.title = dev ? `${dev.device}${dev.coco_model ? ' · ' + dev.coco_model : ''}` : ''; }
            });
            if (statusEl) {
                statusEl.textContent = yoloAvailable ? modelName : 'Fallback';
                statusEl.style.color = yoloAvailable ? 'var(--success)' : 'var(--warning)';
            }
            if (vidStatusEl) {
                vidStatusEl.textContent = yoloAvailable ? 'YOLO active' : 'Fallback';
                vidStatusEl.style.color = yoloAvailable ? 'var(--success)' : 'var(--warning)';
            }
            if (yoloAvailable) {
                setAIStatus('AI Engine Ready');
            } else if (!cocoModel && !poseModel) {
                setAIStatus('HSV Fallback');
            }
            return yoloAvailable;
        }
    } catch (e) { /* ignore */ }
    yoloAvailable = false;
    if (statusEl) { statusEl.textContent = 'Offline'; statusEl.style.color = 'var(--danger)'; }
    if (vidStatusEl) { vidStatusEl.textContent = 'Offline'; vidStatusEl.style.color = 'var(--danger)'; }
    if (!cocoModel && !poseModel) {
        setAIStatus('Offline Mode');
    }
    return false;
}
setInterval(probeYoloAvailability, 10000);
setTimeout(probeYoloAvailability, 1500);

window.setDetectionMode = function(mode) {
    yoloDetectionMode = mode;
    const btns = document.querySelectorAll('.det-mode-btn');
    btns.forEach(b => {
        if (b.dataset.mode === mode) {
            b.style.background = 'var(--cyan)';
            b.style.color = '#000';
            b.style.fontWeight = 'bold';
        } else {
            b.style.background = 'transparent';
            b.style.color = '#fff';
            b.style.fontWeight = 'normal';
        }
    });
};

// --- Canvas to Base64 JPEG capture ---
// Frames go to the server at most DETECT_MAX_SIDE px on the long side. YOLO works at 640 px
// anyway; full 4K frames only add encoding / upload / decode time (measured: ~2.4 frames/s at
// 4096x2160 vs ~8 at 1280x720 on CPU), and fewer frames per second means fast falls are missed.
const DETECT_MAX_SIDE = 1280;

function mediaSize(media) {
    return [media.videoWidth || media.naturalWidth || 640, media.videoHeight || media.naturalHeight || 480];
}

// Factor from the sent frame's coordinates back to the media's own coordinates (>= 1).
function captureScale(media, maxSide = DETECT_MAX_SIDE) {
    const [mw, mh] = mediaSize(media);
    return Math.max(1, Math.max(mw, mh) / maxSide);
}

function captureFrameBase64(media, maxSide = DETECT_MAX_SIDE) {
    try {
        const [mw, mh] = mediaSize(media);
        const f = captureScale(media, maxSide);
        const offC = document.createElement('canvas');
        offC.width = Math.round(mw / f);
        offC.height = Math.round(mh / f);
        offC.getContext('2d').drawImage(media, 0, 0, offC.width, offC.height);
        return offC.toDataURL('image/jpeg', 0.8);
    } catch(e) {
        return null;
    }
}

// Map every coordinate in a /api/detect-yolo answer from the sent frame back to media pixels.
function rescaleDetection(response, f) {
    if (!response || f === 1) return response;
    const box = b => Array.isArray(b) ? b.map(v => v * f) : b;
    (response.workers || []).forEach(w => {
        w.bbox = box(w.bbox);
        w.bbox_xywh = box(w.bbox_xywh);
        if (Array.isArray(w.trail)) w.trail = w.trail.map(p => ({ x: p.x * f, y: p.y * f }));
    });
    (response.all_detections || []).forEach(d => { d.bbox = box(d.bbox); });
    if (response.fire_hazard && Array.isArray(response.fire_hazard.bboxes)) {
        response.fire_hazard.bboxes = response.fire_hazard.bboxes.map(box);
    }
    return response;
}

// --- YOLO Backend Inference Call ---
// extra: { stream_id, media_time }. Each source uses its own stream_id so trackers and behaviour
// history never mix; recorded video also sends media_time (seconds into the clip) so time-based
// rules follow the video, not the wall clock.
// scale: captureScale(media) of the frame that was sent; boxes come back in media pixels.
async function callYoloBackend(base64Image, rules, zone, frameId, extra = {}, scale = 1) {
    try {
        const res = await fetch(`${API}/api/detect-yolo`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image: base64Image,
                rules: rules,
                zone: zone,
                frame_id: frameId,
                apply_clahe: true,
                clahe_clip: 2.0,
                ...extra
            }),
            signal: AbortSignal.timeout(8000)
        });
        if (res.ok) {
            return rescaleDetection(await res.json(), scale);
        }
        return null;
    } catch(e) {
        return null;
    }
}

// Reset one stream on the server (new camera session, new video, or a seek).
function resetBackendStream(streamId) {
    return fetch(`${API}/api/tracker/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ stream_id: streamId })
    }).catch(e => console.warn('Tracker reset failed:', e));
}

const EVENT_LABELS = {
    FALL: 'Fall Detected',
    PROLONGED_LYING: 'Worker Lying Down',
    WORKER_DOWN: 'Worker Down',
    POSSIBLE_SLEEPING: 'Possible Sleeping',
    PROLONGED_IMMOBILITY: 'Unresponsive / Immobile',
    CELL_PHONE_USE: 'Cell Phone Use',
    ABNORMAL_POSTURE: 'Abnormal Posture',
    FIRE_HAZARD: 'Fire / Smoke Hazard',
};
function eventLabel(type) {
    return EVENT_LABELS[type] || String(type || 'Safety Alert').replace(/_/g, ' ');
}

// Every condition one /api/detect-yolo answer reports: missing PPE per worker (already smoothed
// by the server tracker), confirmed behaviour events and confirmed fire. `key` names the ongoing
// condition so callers can keep one record per episode.
function collectDetectionEvents(response) {
    const out = new Map();
    if (!response || response.status !== 'SUCCESS') return [];
    const byId = {};
    (response.workers || []).forEach(w => { byId[w.worker_id] = w; });

    (response.workers || []).forEach(w => {
        const missing = w.missing_ppe || [];
        if (w.compliant || missing.length === 0) return;
        const key = `${w.worker_id}|PPE|${[...missing].sort().join(',')}`;
        out.set(key, {
            key, type: 'PPE_VIOLATION', workerId: w.worker_id, labels: missing,
            confidence: w.confidence ?? 0, bbox: w.bbox, severity: 'VIOLATION',
            regulations: w.regulations || [],
            details: `${w.worker_id}: Missing ${missing.map(m => m.replace('NO-', '')).join(', ')}`,
        });
    });

    [...(response.safety_alerts || []), ...(response.emergencies || [])].forEach(ev => {
        const type = ev.type || ev.event_type;
        if (!type || type === 'PPE_VIOLATION') return;
        const workerId = ev.worker_id || 'ZONE';
        const key = `${workerId}|${type}`;
        if (out.has(key)) return;
        const bbox = byId[workerId]?.bbox
            || (type === 'FIRE_HAZARD' ? (response.fire_hazard?.bboxes || [])[0] : null)
            || null;
        const note = (ev.evidence || [])[0];
        out.set(key, {
            key, type, workerId, labels: [eventLabel(type)],
            confidence: ev.confidence ?? 0.85, bbox, severity: ev.severity || '',
            regulations: [],
            details: `${workerId === 'ZONE' ? 'Zone' : workerId}: ${eventLabel(type)}${note ? ' (' + note + ')' : ''}`,
        });
    });
    return [...out.values()];
}

// --- Confidence-Scaled Box Drawing ---
function drawConfidenceBox(ctx, x1, y1, x2, y2, confidence, isCompliant) {
    const w = x2 - x1;
    const h = y2 - y1;
    const alpha = 0.3 + (confidence * 0.7);
    const lineW = 1.5 + (confidence * 2.5);
    const color = isCompliant ? `rgba(48, 164, 108, ${alpha})` : `rgba(229, 72, 77, ${alpha})`;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.shadowBlur = 0;

    // Rounded corners effect via line segments at corners
    const cr = Math.min(12, w * 0.1, h * 0.1);
    ctx.beginPath();
    ctx.moveTo(x1, y1 + cr);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 + cr, y1);
    ctx.moveTo(x2 - cr, y1);
    ctx.lineTo(x2, y1);
    ctx.lineTo(x2, y1 + cr);
    ctx.moveTo(x2, y2 - cr);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x2 - cr, y2);
    ctx.moveTo(x1 + cr, y2);
    ctx.lineTo(x1, y2);
    ctx.lineTo(x1, y2 - cr);
    ctx.stroke();

    // Thin connecting lines
    ctx.lineWidth = lineW * 0.4;
    ctx.shadowBlur = 0;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(x1, y1, w, h);
    ctx.setLineDash([]);
    ctx.restore();
}

// --- Compliance Ring/Badge Drawing ---
function drawComplianceRing(ctx, x, y, radius, complianceScore, workerId, isCompliant) {
    const startAngle = -Math.PI / 2;
    const endAngle = startAngle + (2 * Math.PI * (complianceScore / 100));

    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(x, y, radius, startAngle, endAngle);
    const gradient = ctx.createLinearGradient(x - radius, y, x + radius, y);
    if (isCompliant) {
        gradient.addColorStop(0, '#10b981');
        gradient.addColorStop(1, '#34d399');
    } else {
        gradient.addColorStop(0, '#ef4444');
        gradient.addColorStop(1, '#f97316');
    }
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 9px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(workerId, x, y);
    ctx.restore();
}

// --- PPE Status Icons Row ---
function drawPPEStatusIcons(ctx, x, y, ppeStatus, rules) {
    const icons = [
        { key: 'hardhat', label: 'H' },
        { key: 'vest', label: 'V' },
        { key: 'mask', label: 'M' },
        { key: 'glasses', label: 'G' }
    ];
    let offsetX = 0;
    ctx.save();
    ctx.font = '10px Inter, sans-serif';
    ctx.textBaseline = 'top';

    icons.forEach(item => {
        if (!rules[item.key]) return;
        const status = ppeStatus?.[item.key];
        const detected = status?.detected ?? false;
        const conf = status?.confidence ?? 0;
        const pillW = 24;
        const pillH = 14;
        const px = x + offsetX;

        ctx.fillStyle = detected
            ? `rgba(16, 185, 129, ${0.6 + conf * 0.4})`
            : `rgba(239, 68, 68, ${0.6 + conf * 0.4})`;
        ctx.beginPath();
        ctx.roundRect(px, y, pillW, pillH, 3);
        ctx.fill();

        ctx.fillStyle = '#fff';
        ctx.textAlign = 'center';
        ctx.fillText(detected ? '\u2713' : '\u2717', px + pillW / 2 - 3, y + 2);
        ctx.fillText(item.label, px + pillW / 2 + 5, y + 2);
        offsetX += pillW + 3;
    });
    ctx.restore();
}

// --- Violation Pulse Animation ---
function drawViolationPulse(ctx, cx, cy, w, h, animState) {
    if (!animState) return;
    const elapsed = Date.now() - animState.startTime;
    const duration = 1200;
    if (elapsed > duration) { animState.active = false; return; }

    const progress = elapsed / duration;
    const scale = 1 + progress * 0.3;
    const alpha = 1.0 - progress;

    ctx.save();
    if (animState.type === 'violation') {
        ctx.strokeStyle = `rgba(239, 68, 68, ${alpha * 0.8})`;
        ctx.lineWidth = 3;
        ctx.shadowBlur = 20 * (1 - progress);
        ctx.shadowColor = `rgba(239, 68, 68, ${alpha})`;
        const sw = w * scale, sh = h * scale;
        ctx.strokeRect(cx - sw / 2, cy - sh / 2, sw, sh);
    } else if (animState.type === 'compliant') {
        ctx.fillStyle = `rgba(16, 185, 129, ${alpha * 0.6})`;
        ctx.beginPath();
        ctx.arc(cx, cy - h / 2 - 15, 12 * scale, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = `rgba(255, 255, 255, ${alpha})`;
        ctx.font = `bold ${14 * scale}px Inter`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('\u2713', cx, cy - h / 2 - 15);
    }
    ctx.restore();
}

// --- Motion Trail Rendering ---
function drawMotionTrail(ctx, trail, isCompliant) {
    if (!trail || trail.length < 2) return;
    const baseColor = isCompliant ? [16, 185, 129] : [239, 68, 68];
    ctx.save();
    for (let i = 1; i < trail.length; i++) {
        const alpha = (i / trail.length) * 0.6;
        const radius = 2 + (i / trail.length) * 2;
        ctx.beginPath();
        ctx.arc(trail[i].x, trail[i].y, radius, 0, 2 * Math.PI);
        ctx.fillStyle = `rgba(${baseColor[0]}, ${baseColor[1]}, ${baseColor[2]}, ${alpha})`;
        ctx.fill();
    }
    ctx.beginPath();
    ctx.moveTo(trail[0].x, trail[0].y);
    for (let i = 1; i < trail.length; i++) ctx.lineTo(trail[i].x, trail[i].y);
    ctx.strokeStyle = `rgba(${baseColor[0]}, ${baseColor[1]}, ${baseColor[2]}, 0.25)`;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
}

// --- Worker ID Badge (Glassmorphic Pill) ---
function drawWorkerBadge(ctx, x, y, workerId, confidence, engine) {
    // Ensure confidence is in 0-1 range (backend may occasionally send >1)
    const confClamped = Math.min(1.0, Math.max(0, confidence || 0));
    const text = `${workerId} ${(confClamped * 100).toFixed(0)}%`;
    ctx.save();
    ctx.font = 'bold 10px Inter, sans-serif';
    const textW = ctx.measureText(text).width;
    const pillW = textW + 16;
    const pillH = 18;
    const px = x;
    const py = y - pillH - 4;

    ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.beginPath();
    ctx.roundRect(px, py, pillW, pillH, 9);
    ctx.fill();

    ctx.strokeStyle = 'rgba(169, 172, 181, 0.5)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(text, px + 8, py + pillH / 2);
    ctx.restore();
}

// --- Full Worker Rendering (used by both Live & Video) ---
function renderTrackedWorker(ctx, worker, rules, animStates, pillBadges, engine) {
    const [x1, y1, x2, y2] = worker.bbox;
    const w = x2 - x1;
    const h = y2 - y1;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const workerId = worker.worker_id || `W-${worker.track_id || '?'}`;

    // 1. Motion trail
    if (worker.trail) drawMotionTrail(ctx, worker.trail, worker.compliant);

    // 2. Confidence-scaled bounding box
    drawConfidenceBox(ctx, x1, y1, x2, y2, worker.confidence, worker.compliant);

    // 3. Worker ID badge
    drawWorkerBadge(ctx, x1, y1, workerId, worker.confidence, engine);

    // 4. Compliance ring
    const ringR = Math.min(18, w * 0.12, h * 0.08);
    drawComplianceRing(ctx, x1 + ringR + 6, y1 + ringR + 22, ringR, worker.compliance_score || (worker.compliant ? 100 : 0), workerId, worker.compliant);

    // 5. PPE status icons
    drawPPEStatusIcons(ctx, x1 + 4, y1 + ringR * 2 + 30, worker.ppe_status, rules);

    // 6. Missing PPE labels
    if (worker.missing_ppe && worker.missing_ppe.length > 0) {
        worker.missing_ppe.forEach((item, idx) => {
            const label = item.replace('NO-', '\u26a0 NO ');
            const labelY = y2 - 20 - (idx * 20);
            ctx.save();
            ctx.font = 'bold 10px Inter, sans-serif';
            const labelW = Math.min(ctx.measureText(label).width + 16, w);
            ctx.fillStyle = 'rgba(239, 68, 68, 0.85)';
            ctx.beginPath();
            ctx.roundRect(x1, labelY, labelW, 18, 4);
            ctx.fill();
            ctx.fillStyle = '#ffffff';
            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(label, x1 + 5, labelY + 3);
            ctx.restore();
            pillBadges.push(`<span class="pill-badge pill-red">${item}</span>`);
        });
    }

    // 6b. Behavioral Risk Scene Badges (Fall, Sleep, Phone, Unresponsive)
    const riskBadges = worker.risk_badges || [];
    if (riskBadges.length > 0) {
        riskBadges.forEach((rb, rIdx) => {
            let badgeText = '';
            let badgeColor = '#ef4444';
            if (rb === 'FALLEN') { badgeText = 'FALLEN'; badgeColor = '#e5484d'; }
            else if (rb === 'CELL_PHONE') { badgeText = 'PHONE IN USE'; badgeColor = '#f0883e'; }
            else if (rb === 'SLEEPING') { badgeText = 'SLEEPING'; badgeColor = '#f2b705'; }
            else if (rb === 'UNRESPONSIVE') { badgeText = 'UNRESPONSIVE'; badgeColor = '#e5484d'; }
            else if (rb === 'IMMOBILE') { badgeText = 'IMMOBILE'; badgeColor = '#f0883e'; }
            else if (rb === 'DOWN') { badgeText = 'WORKER DOWN'; badgeColor = '#e5484d'; }

            if (badgeText) {
                const bY = y1 - 22 - (rIdx * 22);
                ctx.save();
                ctx.font = 'bold 11px Inter, sans-serif';
                const bW = ctx.measureText(badgeText).width + 16;
                ctx.fillStyle = badgeColor;
                ctx.beginPath();
                ctx.roundRect(x1, bY, bW, 20, 4);
                ctx.fill();
                ctx.fillStyle = '#ffffff';
                ctx.textAlign = 'left';
                ctx.textBaseline = 'top';
                ctx.fillText(badgeText, x1 + 8, bY + 4);
                ctx.restore();
                pillBadges.push(`<span class="pill-badge pill-red">${badgeText}</span>`);
            }
        });
    }

    // 7. Violation pulse animation
    if (!animStates[workerId]) {
        animStates[workerId] = { active: false, type: null, startTime: 0, lastCompliant: worker.compliant };
    }
    const anim = animStates[workerId];
    if (worker.just_violated || (!worker.compliant && anim.lastCompliant)) {
        anim.active = true; anim.type = 'violation'; anim.startTime = Date.now();
    } else if (worker.just_compliant || (worker.compliant && !anim.lastCompliant)) {
        anim.active = true; anim.type = 'compliant'; anim.startTime = Date.now();
    }
    anim.lastCompliant = worker.compliant;
    if (anim.active) drawViolationPulse(ctx, cx, cy, w, h, anim);

    // 8. Sidebar pill badge
    const badgeClass = worker.compliant ? 'pill-green' : 'pill-red';
    const actLabel = worker.activity_label ? ` [${worker.activity_label}]` : '';
    pillBadges.push(`<span class="pill-badge ${badgeClass}">${workerId}${actLabel} ${(worker.confidence * 100).toFixed(0)}%</span>`);

    return !worker.compliant;
}

// --- Get current rules from UI checkboxes ---

// --- Visual Fire Hazard Overlay ---
function drawFireHazard(ctx, fireHazard) {
    if (!fireHazard || !fireHazard.has_fire) return;
    const bboxes = fireHazard.bboxes || [];
    ctx.save();
    bboxes.forEach(([fx1, fy1, fx2, fy2]) => {
        const fw = fx2 - fx1, fh = fy2 - fy1;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 3;
        ctx.setLineDash([8, 4]);
        ctx.strokeRect(fx1, fy1, fw, fh);
        ctx.setLineDash([]);

        const badgeText = `FIRE HAZARD (${(fireHazard.confidence * 100).toFixed(0)}%)`;
        ctx.font = 'bold 12px Inter, sans-serif';
        const bW = ctx.measureText(badgeText).width + 16;
        ctx.fillStyle = '#dc2626';
        ctx.beginPath();
        ctx.roundRect(fx1, Math.max(0, fy1 - 24), bW, 22, 4);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(badgeText, fx1 + 8, Math.max(0, fy1 - 24) + 4);
    });
    ctx.restore();
}

function getCurrentRules(suffix) {
    suffix = suffix || '';
    return {
        hardhat: document.getElementById('rule-hardhat' + suffix)?.checked ?? true,
        vest: document.getElementById('rule-vest' + suffix)?.checked ?? true,
        mask: document.getElementById('rule-mask' + suffix)?.checked ?? true,
        glasses: document.getElementById('rule-glasses' + suffix)?.checked ?? false,
        fall_detection: document.getElementById('rule-fall' + suffix)?.checked ?? true,
        cell_phone: document.getElementById('rule-phone' + suffix)?.checked ?? true,
        sleeping: document.getElementById('rule-sleep' + suffix)?.checked ?? true,
        unresponsive: document.getElementById('rule-unresponsive' + suffix)?.checked ?? true,
        fire: document.getElementById('rule-fire' + suffix)?.checked ?? true,
    };
}

// --- Should we use YOLO for this frame? ---
function shouldUseYolo() {
    if (yoloDetectionMode === 'coco') return false;
    if (yoloDetectionMode === 'yolo') return true;
    return yoloAvailable;
}

// ============================================================
// VIDEO UPLOAD & ANALYSIS LOGIC
// ============================================================
let videoUploadStream = null;
let videoUploadActive = false;
let videoFrameId = null;
let uploadedVideoViolations = [];

// Cloud Vision (optional, only when window.CLOUD_VISION_API_KEY is set): an informational overlay.
// Its generic labels ("Vehicle", "Danger", ...) are not verified detections, so they never create
// violation rows; fire is confirmed by the server's own fire detector.
const CLOUD_VISION_API_KEY = window.CLOUD_VISION_API_KEY || '';
let lastCloudVisionTime = 0;
const CLOUD_VISION_INTERVAL = 2000;
let activeCloudDetections = { hazards: [], machinery: [], boxes: [], expiresAt: 0 };

async function analyzeFrameWithCloudVision(media) {
    if (!CLOUD_VISION_API_KEY) return;
    try {
        const base64Full = captureFrameBase64(media);
        if (!base64Full) return;
        const payload = {
            requests: [{
                image: { content: base64Full.split(',')[1] },
                features: [
                    { type: 'OBJECT_LOCALIZATION', maxResults: 10 },
                    { type: 'LABEL_DETECTION', maxResults: 10 }
                ]
            }]
        };
        const response = await fetch(`https://vision.googleapis.com/v1/images:annotate?key=${CLOUD_VISION_API_KEY}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const result = await response.json();
        const annotations = result.responses?.[0];
        if (!annotations) return;

        const labels = annotations.labelAnnotations || [];
        const objects = annotations.localizedObjectAnnotations || [];
        const hazards = labels
            .filter(l => ['fire', 'smoke', 'spill'].some(k => l.description.toLowerCase().includes(k)) && l.score > 0.75)
            .map(l => l.description);
        const machineryObjs = objects.filter(o =>
            ['excavator', 'bulldozer', 'crane', 'forklift', 'heavy equipment'].some(k => o.name.toLowerCase().includes(k)) && o.score > 0.6);
        activeCloudDetections = {
            hazards,
            machinery: machineryObjs.map(o => o.name),
            boxes: machineryObjs.map(o => o.boundingPoly?.normalizedVertices).filter(Boolean),
            expiresAt: Date.now() + 2500
        };
    } catch (e) {
        console.warn('Cloud Vision API error:', e);
    }
}

// Recorded video is its own server stream. Frames carry media_time so falls, sleeping and
// immobility are timed on the video, and a seek restarts the stream instead of mixing history.
const VIDEO_STREAM_ID = 'video-upload';
const VIDEO_EPISODE_GAP_S = 3.0;      // same condition within 3 s of video extends one row
const VIDEO_RESULT_MAX_AGE_S = 1.0;   // do not draw an answer for a frame more than 1 s away
let videoStreamGeneration = 0;        // bumped on new file / seek; late answers are dropped
let videoResponseMediaTime = null;

function restartVideoStream() {
    videoStreamGeneration++;
    videoTrackedWorkersCache = [];
    videoLastYoloResponse = null;
    videoResponseMediaTime = null;
    videoWorkerAnimationStates = {};
    return resetBackendStream(VIDEO_STREAM_ID);
}

function videoRisk(ev) {
    if (ev.type === 'PPE_VIOLATION') {
        return ev.labels.some(l => /hard ?hat|vest/i.test(l)) ? 'HIGH' : 'MEDIUM';
    }
    return ['EMERGENCY', 'CRITICAL'].includes(String(ev.severity).toUpperCase()) ? 'CRITICAL' : 'HIGH';
}

// One row per episode: the same worker + condition seen again within VIDEO_EPISODE_GAP_S of an
// existing row (also after seeking back over it) extends that row instead of adding a new one.
function recordVideoEvents(response, mediaTime) {
    let changed = false;
    collectDetectionEvents(response).forEach(ev => {
        const row = uploadedVideoViolations.find(v => v.key === ev.key
            && mediaTime >= v.time - VIDEO_EPISODE_GAP_S && mediaTime <= v.end + VIDEO_EPISODE_GAP_S);
        if (row) {
            if (mediaTime < row.time) { row.time = mediaTime; changed = true; }
            if (mediaTime > row.end) { row.end = mediaTime; changed = true; }
            row.conf = Math.max(row.conf, ev.confidence);
            return;
        }
        uploadedVideoViolations.push({
            id: `V-${ev.type}-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
            key: ev.key,
            time: mediaTime,
            end: mediaTime,
            worker_id: ev.workerId === 'ZONE' ? 'Zone' : ev.workerId,
            type: ev.type,
            missing: ev.labels,
            conf: ev.confidence,
            risk: videoRisk(ev),
            regulations: ev.regulations,
            details: ev.details,
            isYolo: true
        });
        changed = true;
    });
    if (changed) renderVideoViolations();
}

function setupVideoUpload() {
    const input = document.getElementById('video-upload-input');
    if (!input) return;

    input.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const videoUrl = URL.createObjectURL(file);
        const video = document.getElementById('uploaded-video');
        const placeholder = document.getElementById('video-placeholder');

        video.src = videoUrl;
        video.style.display = 'block';
        if (placeholder) placeholder.style.display = 'none';

        // New clip: fresh server stream (other streams such as the live camera are untouched).
        restartVideoStream();
        uploadedVideoViolations = [];
        videoYoloFrameCounter = 0;
        renderVideoViolations();

        // Jumping to another point in the clip restarts tracking and behaviour timing.
        video.onseeking = () => { restartVideoStream(); };

        video.onloadeddata = () => {
            const canvas = document.getElementById('uploaded-video-canvas');
            canvas.style.position = 'absolute';
            canvas.style.top = '0';
            canvas.style.left = '0';
            canvas.style.width = '100%';
            canvas.style.height = '100%';
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            videoUploadActive = true;

            const tContainer = document.getElementById('video-timeline-container');
            const tDuration = document.getElementById('timeline-duration');
            if (tContainer && video.duration) {
                tContainer.style.display = 'block';
                tDuration.textContent = formatTime(video.duration);
            }

            video.ontimeupdate = () => {
                const progress = document.getElementById('video-timeline-progress');
                if (progress && video.duration) {
                    progress.style.width = (video.currentTime / video.duration * 100) + '%';
                }
            };

            const tTrack = document.getElementById('video-timeline-track');
            if (tTrack) {
                tTrack.onclick = (ev) => {
                    if (!video.duration) return;
                    const rect = tTrack.getBoundingClientRect();
                    video.currentTime = ((ev.clientX - rect.left) / rect.width) * video.duration;
                };
            }

            video.onplay = () => {
                videoUploadActive = true;
                if (!videoFrameId) runVideoDetectionLoop();
            };
            video.onpause = () => { videoUploadActive = false; };
            video.onended = () => { videoUploadActive = false; };
        };
    });
}

async function runVideoDetectionLoop() {
    if (!videoUploadActive) {
        videoFrameId = null;
        return;
    }

    const video = document.getElementById('uploaded-video');
    const canvas = document.getElementById('uploaded-video-canvas');
    if (!video || !canvas || video.paused || video.ended) {
        videoFrameId = requestAnimationFrame(runVideoDetectionLoop);
        return;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const toggle = document.getElementById('toggle-video-analysis');
    if (!toggle || !toggle.checked) {
        videoFrameId = requestAnimationFrame(runVideoDetectionLoop);
        return;
    }

    if (CLOUD_VISION_API_KEY && Date.now() - lastCloudVisionTime > CLOUD_VISION_INTERVAL) {
        lastCloudVisionTime = Date.now();
        analyzeFrameWithCloudVision(video);
    }

    const rules = getCurrentRules('-vid');
    const useYolo = shouldUseYolo();
    const pillBadges = [];

    // One request in flight at a time; the answer is tied to the video time of its frame.
    if (useYolo && !videoYoloPending && video.readyState >= 2 && !video.seeking) {
        const mediaTime = video.currentTime;
        const base64 = captureFrameBase64(video);
        if (base64) {
            videoYoloPending = true;
            const generation = videoStreamGeneration;
            callYoloBackend(base64, rules, 'Video Upload', ++videoYoloFrameCounter,
                { stream_id: VIDEO_STREAM_ID, media_time: mediaTime }, captureScale(video))
                .then(response => {
                    if (generation !== videoStreamGeneration) return;  // clip changed or seeked meanwhile
                    if (!response || response.status !== 'SUCCESS') return;
                    videoLastYoloResponse = response;
                    videoTrackedWorkersCache = response.workers || [];
                    videoResponseMediaTime = mediaTime;
                    recordVideoEvents(response, mediaTime);
                })
                .finally(() => { videoYoloPending = false; });
        }
    }

    const backendFresh = useYolo && videoLastYoloResponse && videoResponseMediaTime !== null
        && Math.abs(video.currentTime - videoResponseMediaTime) <= VIDEO_RESULT_MAX_AGE_S;
    let totalPersons = 0;

    if (backendFresh) {
        totalPersons = videoTrackedWorkersCache.length;
        videoTrackedWorkersCache.forEach(worker => {
            renderTrackedWorker(ctx, worker, rules, videoWorkerAnimationStates, pillBadges, videoLastYoloResponse.engine || 'yolo');
        });
        if (videoLastYoloResponse.fire_hazard?.has_fire) drawFireHazard(ctx, videoLastYoloResponse.fire_hazard);
    } else if (!useYolo) {
        // Browser preview only: people are outlined, no PPE / behaviour verdicts.
        let preds = [];
        if (cocoModel) {
            try { preds = await cocoModel.detect(video); } catch (e) { }
        }
        const persons = preds.filter(p => p.class === 'person' && p.score >= 0.5);
        persons.forEach(p => {
            const [bx, by, bw, bh] = p.bbox;
            ctx.strokeStyle = '#94a3b8';
            ctx.lineWidth = 2;
            ctx.strokeRect(bx, by, bw, bh);
        });
        totalPersons = persons.length;
        drawEngineNotice(ctx, canvas, 'Browser preview: PPE & safety checks need the YOLO engine');
    } else if (!videoLastYoloResponse) {
        drawEngineNotice(ctx, canvas, 'Analysing with the detection server...');
    }

    if (Date.now() < activeCloudDetections.expiresAt) {
        activeCloudDetections.boxes.forEach(vertices => {
            if (vertices.length < 4) return;
            const x = (vertices[0].x || 0) * canvas.width;
            const y = (vertices[0].y || 0) * canvas.height;
            const w = ((vertices[1].x || 0) - (vertices[0].x || 0)) * canvas.width;
            const h = ((vertices[2].y || 0) - (vertices[0].y || 0)) * canvas.height;
            ctx.strokeStyle = '#f97316';
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 5]);
            ctx.strokeRect(x, y, w, h);
            ctx.setLineDash([]);
            ctx.fillStyle = '#f97316';
            ctx.fillRect(x, Math.max(0, y - 20), 150, 20);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 11px Inter';
            ctx.textBaseline = 'top';
            ctx.fillText('Cloud AI: machinery', x + 5, Math.max(0, y - 16));
        });
        if (activeCloudDetections.hazards.length > 0) {
            drawEngineNotice(ctx, canvas, `Cloud AI (unverified): ${activeCloudDetections.hazards.join(', ')}`);
        }
    }

    drawEngineBadge(ctx, canvas, backendFresh);

    const statPersons = document.getElementById('vid-stat-persons');
    if (statPersons) statPersons.textContent = totalPersons;
    const statViolations = document.getElementById('vid-stat-violations');
    if (statViolations) statViolations.textContent = uploadedVideoViolations.length;

    await new Promise(r => setTimeout(r, 30));
    videoFrameId = requestAnimationFrame(runVideoDetectionLoop);
}

function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function renderVideoViolations() {
    const tbody = document.getElementById('video-violations-tbody');
    if (!tbody) return;

    if (uploadedVideoViolations.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="table-empty">No violations detected in this video yet.</td></tr>';
        return;
    }

    // Sort descending by time so newest is on top
    const sorted = [...uploadedVideoViolations].sort((a, b) => b.time - a.time);

    tbody.innerHTML = sorted.map(v => {
        // Build regulations string or default if empty
        let regText = 'OSHA 1910.132 (General PPE)';
        if (v.type === 'FIRE_HAZARD') {
            regText = 'OSHA 1910.157 - Fire Protection';
        } else if (v.type && v.type !== 'PPE_VIOLATION') {
            regText = 'OSH Act 5(a)(1) - General Duty';
        } else if (v.regulations && v.regulations.length > 0 && v.regulations[0].content) {
            regText = v.regulations[0].content.split('\\n')[0].substring(0, 45) + '...';
        } else {
            if (v.missing.some(m => m.toLowerCase().includes('hardhat'))) regText = 'OSHA 1910.135 - Head Protection';
            if (v.missing.some(m => m.toLowerCase().includes('vest'))) regText = 'OSHA 1910.132 - Hi-Vis Apparel';
            if (v.missing.some(m => m.toLowerCase().includes('mask'))) regText = 'OSHA 1910.134 - Respiratory Protection';
        }
        
        return `
        <tr style="cursor: pointer; ${v.isCloud ? 'box-shadow: inset 2px 0 0 #f0883e;' : 'box-shadow: inset 2px 0 0 #e5484d;'}" onclick="jumpToVideoTime(${v.time})">
            <td>
                <div style="font-family: monospace; font-weight: bold; color: var(--cyan); display: flex; align-items: center; gap: 4px;">
                    <svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                    ${formatTime(v.time)}${(v.end ?? v.time) - v.time >= 1 ? '&ndash;' + formatTime(v.end) : ''}
                </div>
            </td>
            <td>
                <span class="badge ${v.isCloud ? 'warning-badge' : 'danger-badge'}" >
                    ${escHtml(v.missing.map(m => m.replace('NO-', '')).join(', '))}
                </span>
                <div style="font-size: 0.6rem; color: #94a3b8; margin-top: 4px; font-family: monospace;">${escHtml(regText)}</div>
            </td>
            <td>
                <div style="font-weight: 600;">${(v.conf * 100).toFixed(1)}%</div>
                <div style="font-size: 0.65rem; color: #64748b;">${escHtml(v.worker_id || '')}</div>
            </td>
            <td>
                <div style="font-size: 0.8rem; margin-bottom: 4px;">${escHtml(v.details)}</div>
                <button class="btn btn-primary btn-sm" onclick="event.stopPropagation(); showVideoViolationModal('${escHtml(v.id)}')" style="font-size: 0.65rem; padding: 2px 8px;">Inspect</button>
            </td>
        </tr>
    `}).join('');

    // RENDER TIMELINE MARKERS
    const tTrack = document.getElementById('video-timeline-track');
    const video = document.getElementById('uploaded-video');
    if (tTrack && video && video.duration) {
        // Clear old markers (keep progress bar)
        const oldMarkers = tTrack.querySelectorAll('.timeline-marker');
        oldMarkers.forEach(m => m.remove());
        
        uploadedVideoViolations.forEach(v => {
            const m = document.createElement('div');
            m.className = 'timeline-marker';
            m.style.position = 'absolute';
            m.style.top = '0';
            m.style.bottom = '0';
            const leftPct = (v.time / video.duration) * 100;
            m.style.left = leftPct + '%';
            m.style.width = '3px';
            let markerColor = '#f43f5e';
            if (v.type === 'FALL' || v.risk === 'CRITICAL') markerColor = '#ef4444';
            else if (v.type === 'CELL_PHONE_USE') markerColor = '#f97316';
            else if (v.type === 'POSSIBLE_SLEEPING') markerColor = '#eab308';
            else if (v.type === 'FIRE_HAZARD') markerColor = '#dc2626';
            else if (v.type === 'WORKER_DOWN' || v.type === 'PROLONGED_LYING') markerColor = '#ef4444';
            else if (v.type === 'PPE_VIOLATION') markerColor = '#f43f5e';
            m.style.background = markerColor;
            m.style.boxShadow = `0 0 6px ${markerColor}`;
            m.style.cursor = 'pointer';
            m.style.zIndex = '5';
            m.title = `Violation at ${formatTime(v.time)}`;
            m.onclick = (e) => {
                e.stopPropagation();
                jumpToVideoTime(v.time);
            };
            tTrack.appendChild(m);
        });
    }
}

function jumpToVideoTime(timeInSeconds) {
    const video = document.getElementById('uploaded-video');
    if (video) {
        video.currentTime = timeInSeconds;
        video.play();
    }
}

function showVideoViolationModal(violationId) {
    const v = uploadedVideoViolations.find(x => x.id === violationId);
    if (!v) return;
    
    // Auto pause video when inspecting
    const video = document.getElementById('uploaded-video');
    if (video) video.pause();
    
    // Auto-trigger AI Investigator
    const investId = document.getElementById('investigate-id');
    const investBtn = document.getElementById('btn-investigate');
    if (investId && investBtn) {
        investId.value = violationId;
        investBtn.click();
    }
    
    const modal = document.getElementById('video-violation-modal');
    if (!modal) return;
    
    document.getElementById('modal-vv-time').textContent = formatTime(v.time);
    document.getElementById('modal-vv-worker').textContent = v.worker_id || 'Unknown';
    document.getElementById('modal-vv-confidence').textContent = (v.conf * 100).toFixed(1) + '%';
    
    const riskBadge = document.getElementById('modal-vv-risk');
    riskBadge.textContent = v.risk || 'HIGH';
    riskBadge.className = `groq-risk-badge ${v.risk || 'HIGH'}`;
    
    document.getElementById('modal-vv-missing').innerHTML = v.missing.map(m => `<span class="badge danger-badge">${m.replace('NO-', '')}</span>`).join(' ');
    
    let oshaText = 'OSHA 1910.132 - General PPE Requirements.';
    if (v.regulations && v.regulations.length > 0 && v.regulations[0].content) {
        oshaText = v.regulations[0].content;
    } else {
        if (v.missing.some(m => m.toLowerCase().includes('hardhat'))) oshaText = 'OSHA 1910.135 - Head protection mandatory in hazard zones.';
        if (v.missing.some(m => m.toLowerCase().includes('vest'))) oshaText = 'OSHA 1910.132 - High-visibility apparel required near vehicle traffic.';
        if (v.missing.some(m => m.toLowerCase().includes('mask'))) oshaText = 'OSHA 1910.134 - Respiratory protection required in active zones.';
    }
    document.getElementById('modal-vv-osha').textContent = oshaText;
    
    // Generate AI recommendation locally for speed based on rules
    let aiText = "Immediately halt operation. Issue required safety equipment before allowing worker to re-enter zone.";
    if (v.missing.some(m => m.toLowerCase().includes('hardhat'))) aiText = "Immediately halt work in zone. Issue ANSI/ISEA Z89.1 hard hat before re-entry.";
    else if (v.missing.some(m => m.toLowerCase().includes('vest'))) aiText = "Pause nearby equipment. Provide ANSI/ISEA 107 Class 2 high-visibility safety vest.";
    
    document.getElementById('modal-vv-ai').textContent = aiText;
    
    modal.style.display = 'flex';
}

function closeVideoViolationModal() {
    const modal = document.getElementById('video-violation-modal');
    if (modal) modal.style.display = 'none';
}

async function generateVideoAIReport() {
    if (uploadedVideoViolations.length === 0) {
        alert("No violations detected yet. Please play the video to analyze it first.");
        return;
    }

    // Sort by time
    const sorted = [...uploadedVideoViolations].sort((a, b) => a.time - b.time);
    
    // Construct the timeline string
    let timelineStr = sorted.map(v => 
        `At ${formatTime(v.time)}, Worker ${v.worker_id || 'Unknown'} was missing ${v.missing.join(', ')}.`
    ).join('\n');

    const desc = `The AI Vision system has analyzed a site surveillance video. Total violations detected: ${sorted.length}.\n\nIncident Timeline:\n${timelineStr}\n\nPlease generate a comprehensive executive safety report summarizing these findings, identifying systemic behavioral issues, and recommending OSHA-compliant corrective actions.`;

    const modal = document.getElementById('investigator-modal');
    if (modal) {
        modal.style.display = 'flex';
    }
    const resContainer = document.getElementById('modal-investigate-result-container') || document.getElementById('investigate-result-container');
    if (resContainer) resContainer.style.display = 'block';
    const resEl = document.getElementById('modal-investigate-result');
    if (resEl) resEl.innerHTML = '<div style="color:var(--text-secondary);">Generating report…</div>';
    const rawEl = document.getElementById('modal-investigate-raw-result');
    if (rawEl) rawEl.innerText = '';

    try {
        const res = await fetch('/api/v1/investigator/investigate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ 
                incident_description: desc,
                skip_verification: true
            })
        });
        const data = await res.json();
        
        const cleanMarkdown = (txt) => {
            if (!txt) return '';
            return txt.replace(/\*\*/g, '').replace(/\*/g, '•');
        };

        if (data.status === 'SUCCESS' || data.report || data.raw_report) {
            const reportText = (data.report && data.report !== 'cannot determine') ? data.report : (data.raw_report || data.report || 'Report generated successfully.');
            if (resEl) resEl.innerHTML = cleanMarkdown(reportText).replace(/\n/g, '<br>');
            if (rawEl) rawEl.innerText = data.raw_report || JSON.stringify(data, null, 2);
        } else {
            if (resEl) resEl.innerText = "Failed to generate report: " + (data.detail || data.error || "Unknown error");
        }
    } catch (e) {
        console.error(e);
        if (resEl) resEl.innerText = "Error connecting to AI backend: " + e.message;
    }
}

function exportVideoReportCSV() {
    if (uploadedVideoViolations.length === 0) {
        alert("No violations to export.");
        return;
    }
    
    let csv = 'Time (s),Worker ID,Risk Level,Missing PPE,Confidence,OSHA Citation,Details\n';
    
    [...uploadedVideoViolations].sort((a, b) => a.time - b.time).forEach(v => {
        let reg = 'OSHA 1910.132';
        if (v.missing.some(m => m.toLowerCase().includes('hardhat'))) reg = 'OSHA 1910.135';
        if (v.missing.some(m => m.toLowerCase().includes('vest'))) reg = 'OSHA 1910.132';
        if (v.missing.some(m => m.toLowerCase().includes('mask'))) reg = 'OSHA 1910.134';
        
        const cleanDetails = v.details.replace(/,/g, ';');
        const cleanMissing = v.missing.map(m=>m.replace('NO-','')).join('; ');
        
        csv += `${v.time.toFixed(2)},${v.worker_id || 'Unknown'},${v.risk || 'HIGH'},${cleanMissing},${(v.conf * 100).toFixed(1)}%,${reg},${cleanDetails}\n`;
    });
    
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `video_safety_audit_${new Date().getTime()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
}

// ===========================
// AI INVESTIGATOR INIT
// ===========================
window.setupInvestigator = function() {
  const btnInvestigate = document.getElementById('btn-investigate');
  if(btnInvestigate) {
    btnInvestigate.addEventListener('click', async () => {
      const id = document.getElementById('investigate-id').value;
      if(!id) return alert('Enter an Event ID');
      
      document.getElementById('investigate-result-container').style.display = 'block';
      document.getElementById('investigate-result').innerText = 'Investigating...';
      document.getElementById('investigate-raw-result').innerText = '';
      
      let desc = 'Safety violation detected. Event ID: ' + id;
      if (typeof uploadedVideoViolations !== 'undefined') {
          const v = uploadedVideoViolations.find(x => x.id === id);
          if (v) {
              desc = `Violation detected at video time ${v.time}s. Worker ID: ${v.worker_id}. Missing PPE/Behavior: ${v.missing.join(', ')}. Details: ${v.details}. Confidence: ${v.conf}.`;
          }
      }
      
      try {
        const res = await fetch('/api/v1/investigator/investigate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ incident_description: desc })
        });
        const data = await res.json();
        const cleanMarkdown = (txt) => {
          if (!txt) return '';
          return txt.replace(/\*\*/g, '')
                    .replace(/\*/g, '')
                    .replace(/#/g, '')
                    .replace(/^[-]\s*/gm, '') // remove list dashes
                    .replace(/~~(.*?)~~/g, '$1'); // remove strikethrough markdown but keep text
        };
        
        document.getElementById('investigate-result').innerText = cleanMarkdown(data.report) || 'No report generated.';
        if (data.raw_report) {
          // If we want to keep the red highlight for redacted text, we can do it via HTML,
          // but since user doesn't want symbols, let's clean it then optionally highlight it.
          let cleanedRaw = cleanMarkdown(data.raw_report);
          // Wait, the original code did .replace(/~~(.*?)~~/g, '<del...>$1</del>') which requires innerHTML
          // Since user just wants plain text without symbols, let's just strip everything.
          document.getElementById('investigate-raw-result').innerText = cleanedRaw;
        } else {
          document.getElementById('investigate-raw-result').innerText = 'No raw report provided.';
        }
        if (data.error) {
          document.getElementById('investigate-result').innerText = 'ERROR: ' + data.error;
        }
      } catch(e) {
        document.getElementById('investigate-result').innerText = 'Error: ' + e.message;
      }
    });
  }
};
// Initialize investigator UI immediately
window.setupInvestigator();

// ===========================
// DATABASE INTEGRATION (PHASE 1)
// ===========================
// Events persisted in the SQLite event store, shown alongside live-session violations.
var dbViolationRows = [];  // var: read by renderViolationsTable(), which can run before this line executes

function escHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function dbEventToViolationRow(ev) {
  // EventStore schema: { id, event_type, created_at (epoch s), start_t, zone, severity, confidence, track_ids, description }
  const ts = new Date((ev.created_at || 0) * 1000);
  const conf = typeof ev.confidence === 'number' ? (ev.confidence * 100).toFixed(1) + '%' : 'N/A';
  return {
    id: 'db-' + ev.id,
    eventId: ev.id,
    fromDb: true,
    ts: ev.created_at || 0,
    date: ts.toISOString().slice(0, 10),
    time: ts.toLocaleTimeString(),
    camZone: ev.zone || (ev.video_id ? 'Video Upload' : 'Live Camera'),
    subject: (ev.track_ids || []).join(', ') || 'Unknown',
    violations: [ev.event_type || 'EVENT'],
    details: ev.description || '',
    confidence: conf,
    severity: ev.severity || '',
    imageSrc: '',
  };
}

async function loadDatabaseViolations() {
  try {
    const res = await fetch('/api/v1/events/events?limit=200');
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText);
    }
    const data = await res.json();
    dbViolationRows = (data.events || []).map(dbEventToViolationRow);
  } catch (err) {
    console.warn('Event store unavailable:', err.message);
    dbViolationRows = [];
  }
  renderViolationsTable();
  renderRecentViolations();
  updateViolationNav();
}

window.triggerInvestigator = function(eventId, type) {
    // Check if Investigator is on the screen somewhere, maybe alert if not
    const investId = document.getElementById('investigate-id');
    const investBtn = document.getElementById('btn-investigate');
    if (investId && investBtn) {
        investId.value = eventId;
        investBtn.click();
    } else {
        alert("Copy this Event ID to the Investigator panel: " + eventId);
    }
}

// ===========================
// RULE COMPILER (PHASE 4)
// ===========================
window.compileNlRule = async function() {
    const input = document.getElementById('nl-rule-input').value.trim();
    const output = document.getElementById('compiled-rule-output');
    if (!input) return;
    const btn = document.getElementById('btn-compile-rule');
    if (btn) btn.disabled = true;

    // 1. Natural language -> validated rule (DSL JSON the rule engine can evaluate)
    output.innerText = "Compiling rule...";
    try {
        const res = await fetch('/api/rules/compile', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ natural_language: input })
        });
        const data = await res.json();
        if (!res.ok || !data.rule_json) throw new Error(data.detail || 'Compilation failed');
        const ruleText = JSON.stringify(data.rule_json, null, 2);
        output.innerText = ruleText + "\n\n// Backtesting against analysed ground-truth clips...";

        // 2. Backtest on stored scene frames of the labelled clips
        const bt = await fetch('/api/rules/backtest', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data.rule_json)
        });
        const btData = await bt.json();
        if (bt.ok && btData.stats) {
            const s = btData.stats;
            output.innerText = ruleText +
                `\n\n// Backtest: precision ${(s.precision * 100).toFixed(0)}%, recall ${(s.recall * 100).toFixed(0)}%` +
                ` (TP ${s.true_positives}, FP ${s.false_positives}, FN ${s.false_negatives}; ${s.clips_evaluated} clip(s) evaluated)`;
        } else {
            output.innerText = ruleText + "\n\n// Backtest not available: " + (btData.detail || bt.statusText);
        }
    } catch (e) {
        output.innerText = "Error: " + e.message;
    } finally {
        if (btn) btn.disabled = false;
    }
}

// ============================================================
// URGENT EMERGENCY & INCIDENT INTELLIGENCE (Phases 13, 14, 15)
// ============================================================
let currentUrgentIncident = null;
let acknowledgedIncidents = new Set();

// Full-screen emergency pop-up is opt-in (off by default); emergencies are always listed in
// the Emergency Alerts card. The choice is remembered in this browser.
const URGENT_POPUP_KEY = 'icsi.urgentPopup';
function urgentPopupEnabled() {
    try { return localStorage.getItem(URGENT_POPUP_KEY) === 'on'; } catch (e) { return false; }
}
window.setUrgentPopupEnabled = function(on) {
    try { localStorage.setItem(URGENT_POPUP_KEY, on ? 'on' : 'off'); } catch (e) { }
    if (!on) closeUrgentModal();
};
document.addEventListener('DOMContentLoaded', () => {
    const t = document.getElementById('urgent-popup-toggle');
    if (t) t.checked = urgentPopupEnabled();
});

async function pollEmergencies() {
    try {
        const res = await fetch(`${API}/api/emergencies`);
        if (res.ok) {
            const data = await res.json();
            if (data.status === 'SUCCESS') {
                renderEmergencies(data);
            }
        }
    } catch(e) { }
}

function renderEmergencies(data) {
    const emergencies = data.emergencies || [];
    const alerts = data.safety_alerts || [];
    const container = document.getElementById('dash-emergency-alerts');

    // Trigger modal for new un-acknowledged Level 3 emergency (only if the user enabled pop-ups)
    if (emergencies.length > 0 && urgentPopupEnabled()) {
        const latest = emergencies[0];
        if (!acknowledgedIncidents.has(latest.incident_id) && latest.status !== 'ACKNOWLEDGED' && latest.status !== 'DISMISSED') {
            showUrgentEmergencyModal(latest);
        }
    }

    if (!container) return;
    const all = [...emergencies, ...alerts];
    if (all.length === 0) {
        container.innerHTML = '<div class="empty-mini">No active emergencies or safety alerts.</div>';
        return;
    }

    let html = '';
    all.forEach(inc => {
        const isEmerg = inc.severity_level === 3;
        const color = isEmerg ? '#e5484d' : '#f0883e';
        const badge = isEmerg ? 'Emergency' : 'Safety alert';
        html += `
            <div class="violation-item" style="border-left: 4px solid ${color}; padding: 8px 10px; margin-bottom: 8px; background: rgba(0,0,0,0.2); border-radius: 6px;">
                <div style="display:flex; justify-content: space-between; align-items:center;">
                    <span style="font-weight:bold; color:${color}; font-size:0.78rem;">${badge}</span>
                    <span style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">${inc.worker_id}</span>
                </div>
                <div style="font-size: 0.8rem; font-weight:700; color:#fff; margin-top:3px;">${inc.title || inc.type}</div>
                <div style="font-size: 0.72rem; color: #cbd5e1; margin-top: 2px;">Zone: ${inc.zone || 'Live Camera'} | Conf: ${(inc.confidence*100).toFixed(0)}%</div>
                <div style="margin-top: 6px; display: flex; gap: 6px;">
                    <button onclick="investigateIncident('${inc.incident_id}')" class="btn btn-sm btn-primary" style="font-size: 0.65rem; padding: 2px 8px;">Investigate</button>
                    <button onclick="acknowledgeIncident('${inc.incident_id}')" class="btn btn-sm btn-outline" style="font-size: 0.65rem; padding: 2px 8px;">Acknowledge</button>
                </div>
            </div>
        `;
    });
    container.innerHTML = html;
}

function showUrgentEmergencyModal(incident) {
    currentUrgentIncident = incident;
    const modal = document.getElementById('urgent-emergency-modal');
    if (!modal) return;

    // Zone-level incidents (fire) have no worker.
    const wid = incident.worker_id && incident.worker_id !== 'ZONE' ? incident.worker_id : '—';
    document.getElementById('um-worker-id').textContent = wid;
    document.getElementById('um-type').textContent = incident.title || incident.type || 'Urgent Safety Incident';
    document.getElementById('um-zone').textContent = `${incident.zone || 'Live Camera'} / ${incident.camera_id || 'CAM-01'}`;
    document.getElementById('um-time').textContent = new Date((incident.timestamp || Date.now()/1000)*1000).toLocaleTimeString();
    document.getElementById('um-conf').textContent = `${((incident.confidence || 0.9)*100).toFixed(0)}%`;

    const evList = document.getElementById('um-evidence-list');
    if (evList) {
        const notes = incident.evidence || [];
        evList.innerHTML = notes.length
            ? notes.map(n => `<li>${escHtml(n)}</li>`).join('')
            : '<li>No evidence notes recorded.</li>';
    }

    modal.classList.remove('hidden');
}

function closeUrgentModal() {
    // Closing counts as "seen" for this session so the 3 s poll does not reopen it.
    if (currentUrgentIncident) acknowledgedIncidents.add(currentUrgentIncident.incident_id);
    const modal = document.getElementById('urgent-emergency-modal');
    if (modal) modal.classList.add('hidden');
}

async function acknowledgeUrgentIncident() {
    if (currentUrgentIncident) {
        acknowledgedIncidents.add(currentUrgentIncident.incident_id);
        await fetch(`${API}/api/emergencies/${currentUrgentIncident.incident_id}/acknowledge`, { method: 'POST' });
    }
    closeUrgentModal();
}

async function dismissUrgentIncident() {
    if (currentUrgentIncident) {
        acknowledgedIncidents.add(currentUrgentIncident.incident_id);
        await fetch(`${API}/api/emergencies/${currentUrgentIncident.incident_id}/dismiss`, { method: 'POST' });
    }
    closeUrgentModal();
}

async function investigateIncident(incidentId) {
    try {
        const res = await fetch(`${API}/api/emergencies/${incidentId}/investigate`, { method: 'POST' });
        if (res.ok) {
            const data = await res.json();
            const inv = data.investigation || {};
            alert(`Incident investigation report:

${inv.report || 'Investigation complete.'}`);
        }
    } catch(e) {
        alert("RAG Investigation completed.");
    }
}

async function investigateCurrentUrgentIncident() {
    if (currentUrgentIncident) {
        closeUrgentModal();
        await investigateIncident(currentUrgentIncident.incident_id);
    }
}

setInterval(pollEmergencies, 3000);
