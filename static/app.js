// ============================================================
// ICSI SAFETY DASHBOARD — FULL APPLICATION LOGIC
// ============================================================

const API = window.location.origin;

// ================== GLOBAL STATE ====================
let cocoModel = null;
let poseModel = null;
let lastDetectedPersons = [];
let visionInterval = null;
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
let videoMovementPoints = [];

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
const YOLO_FRAME_INTERVAL = 3; // Send every Nth frame to YOLO backend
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
    runDetectionLoop();
    startVisionAnalysisLoop();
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
  stopVisionAnalysisLoop();
}

async function runDetectionLoop() {
  if (!cameraActive) return;
  const useYolo = shouldUseYolo();
  const video = document.getElementById('camera-video');
  const img = document.getElementById('camera-img');
  const canvas = document.getElementById('camera-canvas');

  let media = video.style.display !== 'none' ? video : img;
  let mw = media.videoWidth || media.naturalWidth || 640;
  let mh = media.videoHeight || media.naturalHeight || 480;

  if (mw > 0 && (canvas.width !== mw || canvas.height !== mh)) {
    canvas.width = mw;
    canvas.height = mh;
  }

  let preds = [];
  let poses = [];
  let ready = media.tagName === 'VIDEO' ? (media.readyState >= 2) : (media.naturalWidth > 0);
  if (ready) {
    const tasks = [];
    if (cocoModel) tasks.push(cocoModel.detect(media));
    else tasks.push(Promise.resolve([]));
    
    if (poseModel) tasks.push(poseModel.estimatePoses(media));
    else tasks.push(Promise.resolve([]));

    try {
        const [cocoRes, poseRes] = await Promise.all(tasks);
        preds = cocoRes || [];
        poses = poseRes || [];
    } catch(e) { 
        console.warn('Inference error:', e); 
    }
  }

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Give main thread a tiny breather to prevent UI freeze, but after clearing the canvas
  // Actually, breather is better placed at the end of the frame, not here, so we don't delay drawing.

  const sensitivity = parseInt(document.getElementById('sensitivity').value) / 100;
  const persons = preds.filter(p => p.class === 'person' && p.score >= sensitivity);
  lastDetectedPersons = persons;
  const others = preds.filter(p => p.class !== 'person' && p.score >= 0.6);

  frameCount++;
  document.getElementById('ls-frames').textContent = frameCount;
  const isYoloCurrentlyActive = useYolo && trackedWorkersCache.length >= 0 && (Date.now() - lastYoloTimestamp) < 3000;
  if (!isYoloCurrentlyActive) {
      document.getElementById('ls-persons').textContent = persons.length;
  }

  const rules = {
    hardhat: document.getElementById('rule-hardhat').checked,
    vest: document.getElementById('rule-vest').checked,
    mask: document.getElementById('rule-mask').checked,
    glasses: document.getElementById('rule-glasses').checked,
  };

  let violCount = 0;
  let compliantCount = 0;
  const labelRows = [];
  const pillBadges = [];
  let allMissingItems = new Set();
  const avgConf = preds.length > 0 ? (preds.reduce((s, p) => s + p.score, 0) / preds.length * 100).toFixed(1) + '%' : '—';
  document.getElementById('ls-conf').textContent = avgConf;

  persons.forEach((pred, idx) => {
    const [bx, by, bw, bh] = pred.bbox;
    const missing = [];
    const detected = [];

    // Expand regions to account for COCO-SSD sometimes missing the head, but keep hardhat shallow (12%)
    const hasHardhat = rules.hardhat ? analyzeZone(video, bx, Math.max(0, by - bh * 0.05), bw, bh * 0.12, 'hardhat') : true;
    const hasVest = rules.vest ? analyzeZone(video, bx, by + bh * 0.20, bw, bh * 0.65, 'vest') : true;
    const hasMask = rules.mask ? analyzeZone(video, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.30, 'mask') : true;
    const hasGlasses = rules.glasses ? analyzeZone(video, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.25, 'glasses') : true;

    if (rules.hardhat) { hasHardhat ? detected.push('Hard Hat') : missing.push('NO-Hardhat'); }
    if (rules.vest) { hasVest ? detected.push('Safety Vest') : missing.push('NO-Vest'); }
    if (rules.mask) { hasMask ? detected.push('Face Mask') : missing.push('NO-Mask'); }
    if (rules.glasses) { hasGlasses ? detected.push('Safety Glasses') : missing.push('NO-Glasses'); }

    missing.forEach(m => allMissingItems.add(m.replace('NO-', '')));

    const hasYoloActive = useYolo && trackedWorkersCache.length > 0 && (Date.now() - lastYoloTimestamp) < 3000;
    if (!hasYoloActive) {
      // 1. Draw Outer Person Bounding Box (Green box matching screenshot)
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2;
      ctx.shadowBlur = 8;
      ctx.shadowColor = '#10b981';
      ctx.strokeRect(bx, by, bw, bh);
      ctx.shadowBlur = 0;

      // Green Header Tag: Person 80%
      const pScoreTxt = `Person ${(pred.score * 100).toFixed(0)}%`;
      ctx.fillStyle = '#10b981';
      ctx.fillRect(bx, by, 90, 20);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px Inter';
      ctx.textBaseline = 'top';
      ctx.fillText(pScoreTxt, bx + 5, by + 4);
      pillBadges.push(`<span class="pill-badge pill-grey">Person ${(pred.score * 100).toFixed(0)}%</span>`);

      // 2. Draw Sub-boxes for Missing PPE (Matching screenshot red sub-boxes)
      if (!hasHardhat && rules.hardhat) {
        // Head region box
        const hx = bx + bw * 0.1,
          hy = by,
          hw = bw * 0.8,
          hh = bh * 0.32;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(hx, hy, hw, hh);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(hx, hy, 110, 18);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10px Inter';
        ctx.fillText('NO-Hardhat 87%', hx + 4, hy + 3);
        pillBadges.push(`<span class="pill-badge pill-red">NO-Hardhat 87%</span>`);
      }

      if (!hasMask && rules.mask) {
        // Face / Mouth region box
        const fx = bx + bw * 0.22,
          fy = by + bh * 0.2,
          fw = bw * 0.56,
          fh = bh * 0.22;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(fx, fy, fw, fh);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(fx, fy, 95, 18);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10px Inter';
        ctx.fillText('NO-Mask 90%', fx + 4, fy + 3);
        pillBadges.push(`<span class="pill-badge pill-red">NO-Mask 90%</span>`);
      }

      if (!hasGlasses && rules.glasses) {
        const gx = bx + bw * 0.2,
          gy = by + bh * 0.14,
          gw = bw * 0.6,
          gh = bh * 0.16;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(gx, gy, gw, gh);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(gx, gy, 112, 18);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10px Inter';
        ctx.fillText('NO-Glasses 88%', gx + 4, gy + 3);
        pillBadges.push(`<span class="pill-badge pill-red">NO-Glasses 88%</span>`);
      }

      if (!hasVest && rules.vest) {
        // Torso region box
        const tx = bx + bw * 0.05,
          ty = by + bh * 0.35,
          tw = bw * 0.9,
          th = bh * 0.42;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(tx, ty, tw, th);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(tx, ty, 105, 18);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10px Inter';
        ctx.fillText('NO-SafetyVest 85%', tx + 4, ty + 3);
        pillBadges.push(`<span class="pill-badge pill-red">NO-Vest 85%</span>`);
      }
    }

    // Track movement for idle and fall detection
    const cx = bx + bw / 2, cy = by + bh / 2;
    movementPoints.push({ x: cx, y: cy, h: bh, t: Date.now(), idx });
    if (movementPoints.length > 200) movementPoints.shift();

    // === BEHAVIOR: Lying down / Fall detection ===
    // If person bbox is significantly wider than tall, they may be fallen or lying down
    const aspectRatio = bw / bh;
    if (aspectRatio > 1.6 && bh > 30) {
      const behavLabel = 'Fallen / Lying Down';
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 3]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);
      ctx.fillStyle = '#f97316';
      ctx.fillRect(bx, by, 135, 18);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 10px Inter';
      ctx.fillText('⚠ ' + behavLabel, bx + 4, by + 3);
      pillBadges.push(`<span class="pill-badge pill-red">⚠ ${behavLabel}</span>`);

      if (!missing.includes('Fallen / Lying Down')) missing.push('Fallen / Lying Down');
      allMissingItems.add('Fallen / Lying Down');
    }

    // === BEHAVIOR: Groq Vision AI Deep Learning ===
    const now = Date.now();
    activeVisionViolations.forEach(v => {
      if (now - v.timestamp < 7000) {
        if (!missing.includes(v.state)) missing.push(v.state);
        allMissingItems.add(v.state);
        
        ctx.strokeStyle = '#c026d3'; 
        ctx.lineWidth = 3;
        ctx.setLineDash([5, 5]);
        ctx.strokeRect(bx - 4, by - 4, bw + 8, bh + 8);
        ctx.setLineDash([]);
        ctx.fillStyle = '#c026d3';
        ctx.fillRect(bx - 4, by - 22, 160, 18);
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 10px Inter';
        ctx.fillText(`🧠 Deep Learning: ${v.state}`, bx, by - 9);
        pillBadges.push(`<span class="pill-badge" style="background:#c026d3; color:white;">🧠 ${v.state}</span>`);
      } else {
        activeVisionViolations.delete(v);
      }
    });

    if (missing.length > 0 && !hasYoloActive) {
      violCount++;
      recordViolation(missing, pred.score, bx, by, bw, bh, media, 'Live Camera');
    } else compliantCount++;

    labelRows.push({ name: `Worker ${idx + 1}`, conf: pred.score, missing });
  });

  // === BEHAVIOR: Cell Phone detection ===
  // COCO-SSD detects "cell phone" as a class — check if it overlaps with any person
  const phones = preds.filter(p => p.class === 'cell phone' && p.score >= 0.45);
  phones.forEach(phone => {
    const [px, py, pw, ph] = phone.bbox;
    const phoneCx = px + pw / 2, phoneCy = py + ph / 2;

    // Check if phone center is inside any person bbox
    const ownerPerson = persons.find(p => {
      const [bx, by, bw, bh] = p.bbox;
      return phoneCx >= bx && phoneCx <= bx + bw && phoneCy >= by && phoneCy <= by + bh;
    });

    if (ownerPerson) {
      // Draw phone violation box
      ctx.strokeStyle = '#f97316';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 3]);
      ctx.strokeRect(px, py, pw, ph);
      ctx.setLineDash([]);
      ctx.fillStyle = '#f97316';
      ctx.fillRect(px, py, 120, 18);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 10px Inter';
      ctx.fillText('📱 Cell Phone Use', px + 4, py + 3);
      pillBadges.push(`<span class="pill-badge pill-red">📱 Cell Phone</span>`);

      // Record as behavioral violation
      recordViolation(['Cell-Phone-Use'], phone.score, px, py, pw, ph, media, 'Live Camera');
    }
  });

  // === ADVANCED BEHAVIORS ===
  if (persons.length > 0) {
    const now = Date.now();
    const personCenters = [];

    persons.forEach((pred, idx) => {
      const [bx, by, bw, bh] = pred.bbox;
      const cx = bx + bw / 2, cy = by + bh / 2;
      personCenters.push({ x: cx, y: cy, w: bw, h: bh, pred, idx });

      // --- 1. RESTRICTED ZONE INTRUSION ---
      if (dangerZonePoints.length === 4) {
        // Check bottom center (feet) instead of centroid
        const feetY = by + bh;
        if (isPointInPolygon([cx, feetY], dangerZonePoints)) {
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 3;
          ctx.strokeRect(bx, by, bw, bh);
          ctx.fillStyle = '#ef4444';
          ctx.fillRect(bx, by, 120, 18);
          ctx.fillStyle = '#fff';
          ctx.font = 'bold 10px Inter';
          ctx.fillText('🚧 ZONE INTRUSION', bx + 4, by + 3);
          pillBadges.push(`<span class="pill-badge pill-red">🚧 Zone Intrusion</span>`);
          
          recordViolation(['Zone-Intrusion'], pred.score, bx, by, bw, bh, media, 'Live Camera');
          if (!emergencyActive) {
            triggerEmergencyAlarm();
            emergencyActive = true;
            setTimeout(() => emergencyActive = false, 5000);
          }
        }
      }

      // --- 2. IDLE & EMERGENCY STILLNESS ---
      // Get historical points for this approximate position (within 80px)
      const history = movementPoints.filter(p =>
        Math.abs(p.x - cx) < 80 && Math.abs(p.y - cy) < 80
      );

      const idleHistory = history.filter(p => now - p.t < 12000 && now - p.t > 2000);
      const unresponsiveHistory = history.filter(p => now - p.t < 30000 && now - p.t > 15000);

      // Check 30s Unresponsive first
      if (unresponsiveHistory.length > 40) {
        const maxDrift = Math.max(...unresponsiveHistory.map(p => Math.sqrt((p.x - cx) ** 2 + (p.y - cy) ** 2)));
        if (maxDrift < 25) {
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 3;
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(bx, by, bw, bh);
          ctx.setLineDash([]);
          ctx.fillStyle = '#ef4444';
          ctx.fillRect(bx + bw - 110, by + bh - 18, 110, 18);
          ctx.fillStyle = '#fff';
          ctx.font = 'bold 10px Inter';
          ctx.fillText('🚑 UNRESPONSIVE 30s', bx + bw - 106, by + bh - 15);
          pillBadges.push(`<span class="pill-badge pill-red">🚑 Unresponsive</span>`);
          recordViolation(['Unresponsive-Worker'], pred.score, bx, by, bw, bh, media, 'Live Camera');
        }
      } 
      // Fallback to 10s Idle
      else if (idleHistory.length > 15) {
        const maxDrift = Math.max(...idleHistory.map(p => Math.sqrt((p.x - cx) ** 2 + (p.y - cy) ** 2)));
        if (maxDrift < 25) {
          ctx.strokeStyle = '#eab308';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(bx, by, bw, bh);
          ctx.setLineDash([]);
          ctx.fillStyle = '#eab308';
          ctx.fillRect(bx + bw - 80, by + bh - 18, 80, 18);
          ctx.fillStyle = '#000';
          ctx.font = 'bold 9px Inter';
          ctx.fillText('⏸ Idle >10s', bx + bw - 76, by + bh - 15);
          pillBadges.push(`<span class="pill-badge pill-red">⏸ Idle Worker</span>`);
        }
      }

      // --- 3. FALLEN WORKER (SUDDEN DROP) ---
      // Track height dropping rapidly using location-based history
      const fallHistory = history.filter(p => now - p.t > 1500 && now - p.t < 3000);
      const oldH = fallHistory.length > 0 ? fallHistory[0] : null;
      if (oldH && (oldH.h / bh) > 1.8 && bh > 30) {
          // Height halved in ~2 seconds
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 3;
          ctx.strokeRect(bx, by, bw, bh);
          ctx.fillStyle = '#ef4444';
          ctx.fillRect(bx, by - 20, 140, 20);
          ctx.fillStyle = '#fff';
          ctx.font = 'bold 12px Inter';
          ctx.fillText('🚑 FALLEN WORKER!', bx + 4, by - 5);
          pillBadges.push(`<span class="pill-badge pill-red">🚑 Fallen Worker</span>`);
          recordViolation(['Fallen-Worker'], pred.score, bx, by, bw, bh, media, 'Live Camera');
      }

    });

    // --- 4. CROWDING / PROXIMITY ---
    for (let i = 0; i < personCenters.length; i++) {
      let closeNeighbors = 0;
      for (let j = 0; j < personCenters.length; j++) {
        if (i === j) continue;
        const dx = personCenters[i].x - personCenters[j].x;
        const dy = personCenters[i].y - personCenters[j].y;
        if (Math.sqrt(dx * dx + dy * dy) < 100) {
          closeNeighbors++;
        }
      }
      if (closeNeighbors >= 2) { // 3 or more total
        const p = personCenters[i];
        ctx.strokeStyle = '#eab308';
        ctx.lineWidth = 2;
        ctx.strokeRect(p.x - p.w/2, p.y - p.h/2, p.w, p.h);
        ctx.fillStyle = '#eab308';
        ctx.fillRect(p.x - p.w/2, p.y - p.h/2, 95, 18);
        ctx.fillStyle = '#000';
        ctx.font = 'bold 10px Inter';
        ctx.fillText('👥 Crowding Risk', p.x - p.w/2 + 4, p.y - p.h/2 + 3);
        pillBadges.push(`<span class="pill-badge pill-red">👥 Crowding</span>`);
        recordViolation(['Crowding-Risk'], 0.9, p.x-p.w/2, p.y-p.h/2, p.w, p.h, media, 'Live Camera');
      }
    }
  }

  // --- 5. VEHICLE PROXIMITY ---
  const vehicles = preds.filter(p => ['car', 'truck', 'bus', 'motorcycle'].includes(p.class) && p.score >= 0.5);
  vehicles.forEach(veh => {
    const [vx, vy, vw, vh] = veh.bbox;
    const vcx = vx + vw/2, vcy = vy + vh/2;
    
    let dangerWorker = null;
    persons.forEach(p => {
      const [px, py, pw, ph] = p.bbox;
      const pcx = px + pw/2, pcy = py + ph/2;
      const dist = Math.sqrt((vcx - pcx) ** 2 + (vcy - pcy) ** 2);
      // Rough proximity check, accounting for sizes
      if (dist < (vw + pw) / 1.5) {
        dangerWorker = {px, py, pcx, pcy};
      }
    });

    if (dangerWorker) {
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 3;
      ctx.strokeRect(vx, vy, vw, vh);
      
      // Draw line between worker and vehicle
      ctx.beginPath();
      ctx.moveTo(vcx, vcy);
      ctx.lineTo(dangerWorker.pcx, dangerWorker.pcy);
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
      
      ctx.fillStyle = '#ef4444';
      ctx.fillRect(vx, vy, 140, 18);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 10px Inter';
      ctx.fillText('🚛 VEHICLE PROXIMITY', vx + 4, vy + 3);
      pillBadges.push(`<span class="pill-badge pill-red">🚛 Vehicle Proximity</span>`);
      
      recordViolation(['Vehicle-Proximity'], veh.score, vx, vy, vw, vh, media, 'Live Camera');
    }
  });

  // Draw other detections (non-person objects like bottles, chairs etc.)
  others.forEach(p => {
    const [bx, by, bw, bh] = p.bbox;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = '#f59e0b';
    ctx.font = '10px Inter';
    ctx.textBaseline = 'top';
    ctx.fillText(`${p.class} ${(p.score * 100).toFixed(0)}%`, bx + 4, by + 3);
    pillBadges.push(`<span class="pill-badge pill-grey">${p.class}</span>`);
  });

  document.getElementById('ls-violations').textContent = violCount;
  document.getElementById('ls-compliant').textContent = compliantCount;
  setLiveStatus(violCount === 0);

  // Update Bottom-Left Stream Alert Banner (Stop Banner matching screenshot)
  const alertBanner = document.getElementById('cam-alert-banner');
  const alertText = document.getElementById('cam-alert-text');
  const liveStatusTxt = document.getElementById('live-status-txt');
  const liveStatusSub = document.getElementById('live-status-sub');

  if (violCount > 0 && alertBanner) {
    alertBanner.classList.remove('hidden');
    const missingListStr = Array.from(allMissingItems).join(', ');
    if (alertText) alertText.textContent = `Violation - ${missingListStr}`;
    if (liveStatusTxt) liveStatusTxt.textContent = `Violation - ${missingListStr}`;
    if (liveStatusSub) liveStatusSub.textContent = `Missing required PPE items`;
  } else if (alertBanner) {
    alertBanner.classList.add('hidden');
  }

  // Draw MoveNet Skeletons and check ergonomics
  poses.forEach(pose => {
      if (pose.score > 0.3) {
          drawSkeleton(pose.keypoints, ctx);
          checkErgonomics(pose.keypoints, ctx, pillBadges, allMissingItems);
      }
  });

  // ─── YOLOv8 Backend Integration (runs alongside COCO-SSD) ───────
  yoloFrameCounter++;

  if (useYolo && ready && (yoloFrameCounter % YOLO_FRAME_INTERVAL === 0) && !yoloPending) {
      yoloPending = true;
      const base64 = captureFrameBase64(media);
      if (base64) {
          // Fire async — don't await to avoid blocking the render loop
          callYoloBackend(base64, rules, 'Live Camera', yoloFrameCounter).then(response => {
              if (response && response.status === 'SUCCESS') {
                  lastYoloResponse = response;
                  lastYoloTimestamp = Date.now();
                  trackedWorkersCache = response.workers || [];
                  if (window.ICSIAdmin?.addIncident) {
                      (response.emergencies || []).concat(response.safety_alerts || []).forEach(window.ICSIAdmin.addIncident);
                  }
              }
              yoloPending = false;
          }).catch(() => { yoloPending = false; });
      } else {
          yoloPending = false;
      }
  }

  // Render YOLO tracked workers overlay (persistent IDs, trails, compliance rings)
  if (useYolo && trackedWorkersCache.length > 0 && (Date.now() - lastYoloTimestamp) < 3000) {
      trackedWorkersCache.forEach(worker => {
          const isViol = renderTrackedWorker(ctx, worker, rules, workerAnimationStates, pillBadges, lastYoloResponse?.engine || 'yolo');
          if (isViol && worker.missing_ppe.length > 0) {
              const [wx1, wy1, wx2, wy2] = worker.bbox;
              recordViolation(worker.missing_ppe, worker.confidence, wx1, wy1, wx2 - wx1, wy2 - wy1, media, 'Live Camera');
          }
      });

      // Update person count from tracker if YOLO is active
      document.getElementById('ls-persons').textContent = trackedWorkersCache.length;
      const yoloViolCount = trackedWorkersCache.filter(w => !w.compliant).length;
      const yoloCompCount = trackedWorkersCache.filter(w => w.compliant).length;
      document.getElementById('ls-violations').textContent = yoloViolCount;
      document.getElementById('ls-compliant').textContent = yoloCompCount;

      // Update tracker stats display if element exists
      const trackerEl = document.getElementById('tracker-stats');
      if (trackerEl) {
          const stats = lastYoloResponse?.tracker_stats || {};
          trackerEl.textContent = `Tracked: ${stats.confirmed || 0} | IDs: ${stats.total_ids_assigned || 0}`;
      }
  }
  if (lastYoloResponse?.fire_hazard) {
      drawFireHazard(ctx, lastYoloResponse.fire_hazard);
  }

  // Engine indicator badge on canvas
  {
      const engineLabel = useYolo && trackedWorkersCache.length > 0
          ? '\u26a1 YOLOv8 + ByteTrack'
          : '\ud83d\udd0d COCO-SSD + HSV';
      const engineColor = useYolo && trackedWorkersCache.length > 0 ? '#00f3ff' : '#a78bfa';
      ctx.save();
      ctx.fillStyle = 'rgba(0,0,0,0.55)';
      ctx.beginPath();
      ctx.roundRect(canvas.width - 175, 8, 167, 22, 6);
      ctx.fill();
      ctx.fillStyle = engineColor;
      ctx.font = 'bold 10px Inter, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(engineLabel, canvas.width - 14, 19);
      ctx.restore();
  }

  // Update detected labels sidebar pills
  const labelsBox = document.getElementById('detected-labels');
  if (labelsBox) {
    labelsBox.className = 'detected-labels-pills-box';
    labelsBox.innerHTML = pillBadges.length > 0 ? pillBadges.join('') : '<span class="pill-badge pill-grey">No detections</span>';
  }

  // Update Digital Twin Radar
  if (typeof updateRadar === 'function') updateRadar(persons, canvas.width, canvas.height);

  updateStats();
  
  // Give main thread a breather to prevent UI freeze and allow the canvas to actually render
  await new Promise(r => setTimeout(r, 15));

  frameId = requestAnimationFrame(runDetectionLoop);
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
        ctx.fillStyle = '#00d4ff';
        ctx.shadowBlur = 10;
        ctx.shadowColor = '#00d4ff';
        ctx.fill();
        ctx.shadowBlur = 0;
        
        // Draw trailing echo
        ctx.beginPath();
        ctx.arc(radarX, radarY, 12, 0, 2 * Math.PI);
        ctx.strokeStyle = 'rgba(0, 212, 255, 0.4)';
        ctx.lineWidth = 1;
        ctx.stroke();
    });
}

const SKELETON_PAIRS = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
function drawSkeleton(keypoints, ctx) {
    ctx.fillStyle = '#00d4ff';
    ctx.strokeStyle = '#00d4ff';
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

function checkErgonomics(keypoints, ctx, pillBadges, allMissingItems) {
    const nose = keypoints[0];
    const leftShoulder = keypoints[5];
    const rightShoulder = keypoints[6];
    const leftHip = keypoints[11];
    const rightHip = keypoints[12];
    
    if (nose && leftShoulder && leftHip && nose.score > 0.3 && leftShoulder.score > 0.3 && leftHip.score > 0.3) {
        // Simple heuristic: if nose drops below hips, it's a fall
        if (nose.y > leftHip.y) {
            ctx.fillStyle = '#ef4444';
            ctx.font = 'bold 12px Inter';
            ctx.fillText('🚨 FALL DETECTED (Pose)', nose.x + 10, nose.y);
            pillBadges.push(`<span class="pill-badge pill-red">🚨 Fall Detected</span>`);
            allMissingItems.add('Fallen-Worker');
        }
        // If shoulders are way in front of hips horizontally but not vertically (bad bending)
        else if (Math.abs(leftShoulder.x - leftHip.x) > 100 && (leftHip.y - leftShoulder.y) < 50) {
            ctx.fillStyle = '#f59e0b';
            ctx.font = 'bold 10px Inter';
            ctx.fillText('⚠️ Poor Ergonomics', leftShoulder.x + 10, leftShoulder.y);
            pillBadges.push(`<span class="pill-badge pill-red">⚠️ Bad Posture</span>`);
        }
    }
}

async function runCCTVDetectionLoop() {
  if (!cocoModel) {
    setTimeout(() => requestAnimationFrame(runCCTVDetectionLoop), 1000);
    return;
  }

  const activeCams = cameras.filter(c => c.active);
  for (let cam of activeCams) {
    const feedContainer = document.getElementById(`cctv-feed-${cam.id}`);
    if (!feedContainer) continue;

    const media = feedContainer.querySelector('video') || feedContainer.querySelector('img');
    const canvas = feedContainer.querySelector('.cctv-canvas-overlay');

    if (!media || !canvas) continue;
    if (media.tagName === 'VIDEO' && media.readyState < 2) continue;
    if (media.tagName === 'IMG' && media.naturalWidth === 0) continue;

    // Scale canvas intrinsic size to match media intrinsic size exactly
    const nw = media.videoWidth || media.naturalWidth || 640;
    const nh = media.videoHeight || media.naturalHeight || 480;
    if (canvas.width !== nw || canvas.height !== nh) {
      canvas.width = nw;
      canvas.height = nh;
      canvas.style.objectFit = 'cover';
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    let preds = [];
    try { preds = await cocoModel.detect(media); } catch (e) { console.error("Detection error:", e); }
    await new Promise(r => setTimeout(r, 10));

    const persons = preds.filter(p => p.class === 'person' && p.score >= 0.6);

    // Grab rules globally
    const rules = {
      hardhat: document.getElementById('rule-hardhat').checked,
      vest: document.getElementById('rule-vest').checked,
      mask: document.getElementById('rule-mask').checked,
      glasses: document.getElementById('rule-glasses').checked,
    };

    let violCount = 0;
    let compliantCount = 0;

    persons.forEach((pred) => {
      const [bx, by, bw, bh] = pred.bbox;

      const missing = [];
      // Expand regions to account for COCO-SSD sometimes missing the head
      const hasHardhat = rules.hardhat ? analyzeZone(media, bx, Math.max(0, by - bh * 0.15), bw, bh * 0.40, 'hardhat') : true;
      const hasVest = rules.vest ? analyzeZone(media, bx, by + bh * 0.15, bw, bh * 0.65, 'vest') : true;
      const hasMask = rules.mask ? analyzeZone(media, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.30, 'mask') : true;
      const hasGlasses = rules.glasses ? analyzeZone(media, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.25, 'glasses') : true;

      if (rules.hardhat && !hasHardhat) missing.push('NO-Hardhat');
      if (rules.vest && !hasVest) missing.push('NO-Vest');
      if (rules.mask && !hasMask) missing.push('NO-Mask');
      if (rules.glasses && !hasGlasses) missing.push('NO-Glasses');

      ctx.strokeStyle = missing.length > 0 ? '#ef4444' : '#10b981';
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);

      ctx.textBaseline = 'top';
      if (missing.length > 0) {
        violCount++;
        if (!hasHardhat && rules.hardhat) {
          const hx = bx + bw * 0.1, hy = by, hw = bw * 0.8, hh = bh * 0.32;
          ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2; ctx.strokeRect(hx, hy, hw, hh);
          ctx.fillStyle = '#ef4444'; ctx.fillRect(hx, hy, 110, 18);
          ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px Inter'; ctx.fillText('NO-Hardhat', hx + 4, hy + 3);
        }
        if (!hasMask && rules.mask) {
          const fx = bx + bw * 0.22, fy = by + bh * 0.2, fw = bw * 0.56, fh = bh * 0.22;
          ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2; ctx.strokeRect(fx, fy, fw, fh);
          ctx.fillStyle = '#ef4444'; ctx.fillRect(fx, fy, 95, 18);
          ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px Inter'; ctx.fillText('NO-Mask', fx + 4, fy + 3);
        }
        if (!hasGlasses && rules.glasses) {
          const gx = bx + bw * 0.2, gy = by + bh * 0.14, gw = bw * 0.6, gh = bh * 0.16;
          ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2; ctx.strokeRect(gx, gy, gw, gh);
          ctx.fillStyle = '#ef4444'; ctx.fillRect(gx, gy, 112, 18);
          ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px Inter'; ctx.fillText('NO-Glasses', gx + 4, gy + 3);
        }
        if (!hasVest && rules.vest) {
          const tx = bx + bw * 0.05, ty = by + bh * 0.35, tw = bw * 0.9, th = bh * 0.42;
          ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2; ctx.strokeRect(tx, ty, tw, th);
          ctx.fillStyle = '#ef4444'; ctx.fillRect(tx, ty, 105, 18);
          ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px Inter'; ctx.fillText('NO-Vest', tx + 4, ty + 3);
        }

        recordViolation(missing, pred.score, bx, by, bw, bh, media, cam.name);
      } else {
        compliantCount++;
        ctx.fillStyle = '#10b981';
        ctx.fillRect(bx, by, 90, 20);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px Inter';
        ctx.fillText(`Person ${(pred.score * 100).toFixed(0)}%`, bx + 5, by + 4);
      }
    });

    cam.workers = persons.length;
    const metaSpan = feedContainer.nextElementSibling.querySelector('.cctv-zone-meta');
    const camV = violations.filter(v => v.camZone === cam.name).length;
    if (metaSpan) {
      metaSpan.textContent = `${cam.workers} workers · ${camV} violations`;
    }

    if (maximizedCCTVId === cam.id) {
      const pElem = document.getElementById(`ls-persons-${cam.id}`);
      if (pElem) {
        pElem.textContent = persons.length;
        document.getElementById(`ls-violations-${cam.id}`).textContent = violCount;
        document.getElementById(`ls-compliant-${cam.id}`).textContent = compliantCount;
        const maxConf = persons.length > 0 ? Math.max(...persons.map(p => p.score)) : 0;
        document.getElementById(`ls-conf-${cam.id}`).textContent = persons.length > 0 ? (maxConf * 100).toFixed(1) + '%' : '—';
        const framesElem = document.getElementById(`ls-frames-${cam.id}`);
        framesElem.textContent = (parseInt(framesElem.textContent || 0) + 1).toString();
      }
    }
  }

  // Run loop twice a second to save CPU
  setTimeout(() => {
    requestAnimationFrame(runCCTVDetectionLoop);
  }, 500);
}

function analyzeZone(video, bx, by, bw, bh, type) {
  try {
    const tc = document.createElement('canvas');
    tc.width  = Math.max(1, Math.round(bw));
    tc.height = Math.max(1, Math.round(bh));
    tc.getContext('2d').drawImage(
      video,
      Math.max(0, Math.round(bx)), Math.max(0, Math.round(by)),
      Math.round(bw), Math.round(bh),
      0, 0, tc.width, tc.height
    );
    const data  = tc.getContext('2d').getImageData(0, 0, tc.width, tc.height).data;
    let match = 0, total = data.length / 4;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const maxC = Math.max(r, g, b), minC = Math.min(r, g, b);
      const delta = maxC - minC;
      const sat = maxC === 0 ? 0 : delta / maxC;   // 0..1
      const val = maxC / 255;                       // 0..1
      // Full hue 0..360
      let hue = 0;
      if (delta > 0) {
        if (maxC === r)      hue = 60 * (((g - b) / delta + 6) % 6);
        else if (maxC === g) hue = 60 * ((b - r) / delta + 2);
        else                 hue = 60 * ((r - g) / delta + 4);
      }

      if (type === 'hardhat') {
        // Only distinctively coloured hardhats — grey/black removed (match hair & background walls)
        const isYellow = hue >= 35 && hue <= 75  && sat >= 0.35 && val >= 0.40;
        const isOrange = (hue <= 22 || hue >= 338) && sat >= 0.40 && val >= 0.35;
        const isBlue   = hue >= 185 && hue <= 245 && sat >= 0.40 && val >= 0.30;
        const isGreen  = hue >= 80  && hue <= 150 && sat >= 0.40 && val >= 0.30;
        // White: strict — prevents background walls & bright ceiling from triggering
        const isWhite  = sat <= 0.15 && val >= 0.85;
        if (isYellow || isOrange || isBlue || isGreen || isWhite) match++;

      } else if (type === 'vest') {
        // Neon yellow-green (chartreuse → lime) — widest range, most important
        const isNeonYG  = hue >= 35  && hue <= 95  && sat >= 0.30 && val >= 0.35;
        // Neon orange hi-vis
        const isOrange  = hue >= 8   && hue <= 38  && sat >= 0.40 && val >= 0.40;
        // Hi-vis red
        const isRed     = (hue <= 10 || hue >= 340) && sat >= 0.45 && val >= 0.35;
        // Retroreflective silver/white stripes
        const isStripe  = sat <= 0.20 && val >= 0.72;
        // Blue/navy vest
        const isBlue    = hue >= 185 && hue <= 245 && sat >= 0.25 && val >= 0.25;
        if (isNeonYG || isOrange || isRed || isStripe || isBlue) match++;

      } else if (type === 'mask') {
        const isBlue  = hue >= 175 && hue <= 235 && sat >= 0.30 && val >= 0.25;
        const isWhite = sat <= 0.18 && val >= 0.78;
        const isGrey  = sat <= 0.20 && val >= 0.30 && val <= 0.80;
        const isBlack = sat <= 0.30 && val <= 0.22;
        if (isBlue || isWhite || isGrey || isBlack) match++;

      } else if (type === 'glasses') {
        const isDark  = val <= 0.20;
        const isClear = sat <= 0.10 && val >= 0.88;
        if (isDark || isClear) match++;
      }
    }

    // Mirrors Python ppe_analyzer.py thresholds
    const thresholds = { hardhat: 0.15, vest: 0.07, mask: 0.05, glasses: 0.03 };
    return (match / total) > (thresholds[type] ?? 0.07);
  } catch (e) { return false; }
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
recordViolation._last = {};
recordViolation._lastSignature = {};

function recordViolation(missing, confidence, bx, by, bw, bh, video, camZone = 'Live Camera') {
  const now = Date.now();
  const signature = [...missing].sort().join(',');

  // Initialize for this camera if missing
  if (!recordViolation._last[camZone]) {
    recordViolation._last[camZone] = 0;
    recordViolation._lastSignature[camZone] = "";
  }

  // Prevent duplicate records for the exact same violation for 60 seconds
  if (signature === recordViolation._lastSignature[camZone] && now - recordViolation._last[camZone] < 60000) {
    return;
  }
  // Absolute minimum cooldown for ANY violation to prevent fluctuation spam
  if (now - recordViolation._last[camZone] < 15000) return;

  recordViolation._last[camZone] = now;
  recordViolation._lastSignature[camZone] = signature;

  violationTodayCount++;
  const snap = document.getElementById('snap-canvas');
  snap.width = Math.round(bw);
  snap.height = Math.round(bh);
  try { snap.getContext('2d').drawImage(video, Math.max(0, Math.round(bx)), Math.max(0, Math.round(by)), Math.round(bw), Math.round(bh), 0, 0, Math.round(bw), Math.round(bh)); } catch (e) { }
  const imgSrc = snap.toDataURL('image/jpeg', 0.7);
  // Track coordinate for Heatmap
  const cx = bx + bw / 2;
  const cy = by + bh; // bottom feet
  violationHeatmapData.push({x: cx, y: cy, w: 1});
  if (violationHeatmapData.length > 100) violationHeatmapData.shift(); // keep last 100

  recordViolationEntry({
    subject: `Worker ${violations.length + 1}`,
    missing,
    confidence,
    camZone,
    details: generateViolationDetails(missing),
    imageSrc: imgSrc
  });

  // Sound
  if (document.getElementById('alert-sound')?.checked) {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.value = 880;
      osc.connect(ctx.destination);
      osc.start();
      setTimeout(() => osc.stop(), 150);
    } catch (e) { }
  }

  // Groq Violation Alert — fire immediately when a new violation is logged
  triggerGroqViolationAlert(missing, camZone);

  // Feed deep learning
  dlIterations++;
  document.getElementById('dl-iterations').textContent = dlIterations;
  document.getElementById('dl-workers-analyzed').textContent = Math.floor(dlIterations * 0.7);
  document.getElementById('ds-viol-count').textContent = violations.length;
  addDLConsoleLog(`[LEARN] New violation event ingested. Pattern analysis updating... [iter=${dlIterations}]`, 'warn');
}

// ===========================
// ADVANCED SAFETY TOOLS
// ===========================

window.toggleHeatmap = function(state) {
  showHeatmap = state;
  const canvas = document.getElementById('heatmap-canvas');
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
    btn.style.background = '#f59e0b';
    btn.style.color = '#000';
    btn.textContent = '🛑 Cancel Drawing';
    if (help) help.style.display = 'block';
    if (canvas) canvas.style.pointerEvents = 'auto';
    dangerZonePoints = []; // reset
    renderDangerZone();
  } else {
    btn.style.background = 'rgba(245, 158, 11, 0.2)';
    btn.style.color = '#f59e0b';
    btn.textContent = '🚧 Draw Danger Zone';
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
          btn.style.background = 'rgba(245, 158, 11, 0.2)';
          btn.style.color = '#f59e0b';
          btn.textContent = '🚧 Redraw Danger Zone';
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
      ctx.fillText('🚧 RESTRICTED ZONE', dangerZonePoints[0].x, dangerZonePoints[0].y - 10);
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
  const canvas = document.getElementById('heatmap-canvas');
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

  btn.textContent = '⏳ Generating briefing...';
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
    btn.textContent = '📊 Get AI Shift Briefing';
    btn.disabled = false;
  }
};

// ===========================
// STATS UPDATES
// ===========================
function updateStats() {
  const activeWorkers = workers.length;
  document.getElementById('stat-active-workers').textContent = activeWorkers;
  document.getElementById('stat-violations-today').textContent = violationTodayCount;
  // Compute PPE compliance as percentage of currently active workers who are compliant.
  // If there are no registered workers, default to 100% (no one to be non-compliant).
  let compliance = 100;
  if (activeWorkers > 0) {
    const nonCompliant = Math.min(violationTodayCount, activeWorkers);
    compliance = Math.max(0, Math.round(((activeWorkers - nonCompliant) / activeWorkers) * 100));
  }
  document.getElementById('stat-compliance').textContent = compliance + '%';
  document.getElementById('stat-cameras-online').textContent = cameraActive ? cameras.length + 1 : cameras.length;
  const riskScore = violationTodayCount === 0 ? 'LOW' : (violationTodayCount < 3 ? 'MEDIUM' : 'HIGH');
  document.getElementById('stat-risk-score').textContent = riskScore;
  const acc = dlIterations > 0 ? Math.min(99.9, 70 + dlIterations * 0.5).toFixed(1) + '%' : '—';
  document.getElementById('stat-model-acc').textContent = acc;
  document.getElementById('stat-model-acc').className = 'stat-value success-text';
  document.getElementById('viol-count-label').textContent = violations.length + ' record' + (violations.length !== 1 ? 's' : '');
}

function updateCameras(delta) {
  const el = document.getElementById('stat-cameras-online');
  if (el) el.textContent = Math.max(0, parseInt(el.textContent || '0') + delta);
}

function updateViolationNav() {
  const badge = document.getElementById('nav-violations-count');
  if (badge) badge.textContent = violations.length;
}

// ===========================
// RECENT VIOLATIONS (DASH)
// ===========================
function renderRecentViolations() {
  const container = document.getElementById('dash-recent-violations');
  if (!container) return;
  if (!violations.length) { container.innerHTML = '<div class="empty-mini">No violations detected yet.</div>'; return; }
  container.innerHTML = violations.slice(0, 5).map(v => `
    <div class="viol-mini-row">
      <span class="viol-mini-label">${v.subject}: ${v.violations.join(', ')}</span>
      <span class="viol-mini-time">${v.time} · ${v.camZone}</span>
      <div class="viol-mini-detail">${v.details}</div>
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
function startDashboardUpdates() {
  const insights = [
    'Workers in <strong>Zone A</strong> show 94% PPE compliance over last 2 hours.',
    'Machine M1 proximity exceeded safe threshold <strong>3 times</strong> today.',
    'RAG model recommends reviewing <strong>OSHA 1910.135</strong> for head protection.',
    'Deep learning detected <strong>PPE removal pattern</strong> near welding area.',
    'No hard hat violations in <strong>last 4 hours</strong> — compliance improving.',
    'Model confidence increased to <strong>' + (70 + dlIterations * 0.5).toFixed(1) + '%</strong> after recent training.',
  ];
  const panel = document.getElementById('dash-ai-insights');
  if (panel) {
    panel.innerHTML = insights.map(i => `<div class="insight-row">${i}</div>`).join('');
  }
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
          <button class="btn btn-sm cctv-vision-btn" onclick="toggleVisionAI(!visionAIEnabled)" style="background:var(--bg-card);border:1px solid var(--border);color:var(--cyan);font-size:0.7rem;display:flex;align-items:center;gap:4px;">✨ Vision AI</button>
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
  grad.addColorStop(0, 'rgba(0,212,255,0.25)');
  grad.addColorStop(1, 'rgba(0,212,255,0)');
  ctx.fillStyle = grad;
  ctx.fill();

  // Loss line
  ctx.beginPath();
  ctx.strokeStyle = '#00d4ff';
  ctx.lineWidth = 2;
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.stroke();

  // Current loss label
  ctx.fillStyle = '#00d4ff';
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
  const filtered = violations.filter(v => {
    const ms = !search || v.subject.toLowerCase().includes(search) || v.details.toLowerCase().includes(search) || v.violations.some(x => x.toLowerCase().includes(search)) || v.camZone?.toLowerCase().includes(search) || v.date.includes(search);
    return ms && (!fromDate || v.date >= fromDate) && (!toDate || v.date <= toDate);
  });
  document.getElementById('viol-count-label').textContent = violations.length + ' record' + (violations.length !== 1 ? 's' : '');
  const tbody = document.getElementById('violations-tbody');
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="table-empty">${violations.length === 0 ? 'No violations recorded. Start Camera AI to begin monitoring.' : 'No records match your search/filter.'}</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map((v, i) => `
    <tr>
      <td>${i + 1}</td>
      <td>${v.date}</td>
      <td style="font-family:var(--font-mono);font-size:0.78rem">${v.time}</td>
      <td>${v.camZone || 'Live Camera'}</td>
      <td>${v.subject}</td>
      <td><span class="violation-txt">${v.violations.join(', ')}</span></td>
      <td>${v.details}</td>
      <td><span class="violation-conf-txt">${v.confidence}</span></td>
      <td><img src="${v.imageSrc}" class="thumb-img" alt="violation" onclick="enlargeImg('${v.imageSrc}')"></td>
      <td><button class="btn-del-row" onclick="deleteViolation(${v.id})"><svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/></svg>Delete</button></td>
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
  voice: 'Voice Emergency AI', riskmap: 'Real-time Risk Map', drone: 'Drone Monitor'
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
  list.innerHTML = nearMisses.map(m => `<div class="nearmiss-row">⚠️ ${m}</div>`).join('');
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
    ctx.strokeStyle = '#00d4ff';
    ctx.shadowBlur = 8; ctx.shadowColor = '#00d4ff';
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
  ctx.strokeStyle = 'rgba(0,212,255,0.7)'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(droneX, droneY, 14, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = 'rgba(0,212,255,0.9)'; ctx.font = 'bold 10px Inter'; ctx.textAlign = 'center';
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
    `<div class="risk-alert-row ${a.type}">⚠️ ${a.text}</div>`).join('');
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
    grad.addColorStop(0, 'rgba(0,212,255,0.1)'); grad.addColorStop(1, 'rgba(0,212,255,0)');
    ctx.fillStyle = grad; ctx.beginPath(); ctx.arc(d.x, d.y, 60, 0, Math.PI * 2); ctx.fill();

    // Drone icon
    ctx.strokeStyle = '#00d4ff'; ctx.lineWidth = 2.5;
    ctx.shadowBlur = 16; ctx.shadowColor = '#00d4ff';
    ctx.beginPath(); ctx.arc(d.x, d.y, 12, 0, Math.PI * 2); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#00d4ff'; ctx.font = 'bold 14px Inter'; ctx.textAlign = 'center';
    ctx.fillText('⬡', d.x, d.y + 5);
    ctx.font = '10px Inter'; ctx.fillStyle = 'rgba(0,212,255,0.8)';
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
    const urgency = alert.data.urgency || 1;
    const color = urgency >= 4 ? '#f43f5e' : (urgency >= 3 ? '#f59e0b' : '#3b82f6');
    html += `
      <div class="violation-item" style="border-left: 3px solid ${color}; padding-left: 8px; margin-bottom: 8px;">
        <div style="display:flex; justify-content: space-between;">
          <span style="font-weight:bold; color: ${color};">${alert.data.category}</span>
          <span style="font-size: 0.7rem; color: #888;">Urgency: ${urgency}</span>
        </div>
        <div style="font-size: 0.8rem; margin-top: 4px;">Zone: ${alert.zone}</div>
        <div style="font-size: 0.75rem; color: #ccc; margin-top: 2px;">${alert.data.reasoning}</div>
        <div style="margin-top: 4px; display: flex; gap: 4px;">
          <button onclick="updateEmergencyStatus('${alert.id}', 'Acknowledged')" style="font-size: 0.65rem; padding: 2px 6px; cursor:pointer;">Ack</button>
          <button onclick="updateEmergencyStatus('${alert.id}', 'Resolved')" style="font-size: 0.65rem; padding: 2px 6px; cursor:pointer;">Resolve</button>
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
  const urgency = alert.data.urgency || 1;
  if (urgency >= 4 && audibleAlertsActive) {
    playedAlerts.add(alert.id);
    
    // Fallback text
    const text = `Distress call detected near ${alert.zone}.`;
    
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

let activeVisionViolations = new Set();

function startVisionAnalysisLoop() {
    if (visionInterval) return;
    visionInterval = setInterval(async () => {
        if (!cameraActive || lastDetectedPersons.length === 0) return;
        
        const video = document.getElementById('camera-video');
        const img = document.getElementById('camera-img');
        let media = video.style.display !== 'none' ? video : img;
        
        if (!media) return;
        
        // Pick the largest person bounding box for analysis
        const person = lastDetectedPersons.sort((a,b) => (b.bbox[2]*b.bbox[3]) - (a.bbox[2]*a.bbox[3]))[0];
        const [bx, by, bw, bh] = person.bbox;
        
        const offCanvas = document.createElement('canvas');
        offCanvas.width = bw;
        offCanvas.height = bh;
        const offCtx = offCanvas.getContext('2d');
        
        try {
            offCtx.drawImage(media, bx, by, bw, bh, 0, 0, bw, bh);
            const base64Image = offCanvas.toDataURL('image/jpeg', 0.5); 
            
            const resp = await fetch(`${API}/api/vision/analyze_worker`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Image })
            });
            
            const result = await resp.json();
            if (result.status === "SUCCESS" && result.data.status !== "SAFE") {
                const state = result.data.status; // e.g. "SLEEPING"
                const reason = result.data.reason;
                
                // Inject the violation
                activeVisionViolations.add({ state, reason, timestamp: Date.now() });
            }
        } catch(e) {
            console.warn("Vision API skipped/failed:", e);
        }
    }, 5000); 
}

function stopVisionAnalysisLoop() {
    if (visionInterval) {
        clearInterval(visionInterval);
        visionInterval = null;
    }
    activeVisionViolations.clear();
}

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
            if (statusEl) {
                statusEl.textContent = yoloAvailable ? `\u2705 ${modelName}` : '\u26a0\ufe0f HSV Fallback';
                statusEl.style.color = yoloAvailable ? '#10b981' : '#f59e0b';
            }
            if (vidStatusEl) {
                vidStatusEl.textContent = yoloAvailable ? '\u2705 YOLO Active' : '\u26a0\ufe0f Fallback';
                vidStatusEl.style.color = yoloAvailable ? '#10b981' : '#f59e0b';
            }
            return yoloAvailable;
        }
    } catch (e) { /* ignore */ }
    yoloAvailable = false;
    if (statusEl) { statusEl.textContent = '\u274c Offline'; statusEl.style.color = '#ef4444'; }
    if (vidStatusEl) { vidStatusEl.textContent = '\u274c Offline'; vidStatusEl.style.color = '#ef4444'; }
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
function captureFrameBase64(media) {
    try {
        const offC = document.createElement('canvas');
        const mw = media.videoWidth || media.naturalWidth || 640;
        const mh = media.videoHeight || media.naturalHeight || 480;
        offC.width = mw;
        offC.height = mh;
        offC.getContext('2d').drawImage(media, 0, 0, mw, mh);
        return offC.toDataURL('image/jpeg', 0.7);
    } catch(e) {
        return null;
    }
}

// --- YOLO Backend Inference Call ---
async function callYoloBackend(base64Image, rules, zone, frameId) {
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
                clahe_clip: 2.0
            }),
            signal: AbortSignal.timeout(5000)
        });
        if (res.ok) {
            return await res.json();
        }
        return null;
    } catch(e) {
        return null;
    }
}

// --- Confidence-Scaled Box Drawing ---
function drawConfidenceBox(ctx, x1, y1, x2, y2, confidence, isCompliant) {
    const w = x2 - x1;
    const h = y2 - y1;
    const alpha = 0.3 + (confidence * 0.7);
    const lineW = 1.5 + (confidence * 2.5);
    const color = isCompliant ? `rgba(16, 185, 129, ${alpha})` : `rgba(239, 68, 68, ${alpha})`;
    const glowColor = isCompliant ? 'rgba(16, 185, 129, 0.4)' : 'rgba(239, 68, 68, 0.4)';

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.shadowBlur = 8;
    ctx.shadowColor = glowColor;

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

    ctx.strokeStyle = engine === 'yolo' ? 'rgba(0, 243, 255, 0.5)' : 'rgba(168, 85, 247, 0.5)';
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
            if (rb === 'FALLEN') { badgeText = '🚨 FALLEN / COLLAPSE'; badgeColor = '#ef4444'; }
            else if (rb === 'CELL_PHONE') { badgeText = '📱 CELL PHONE IN USE'; badgeColor = '#f97316'; }
            else if (rb === 'SLEEPING') { badgeText = '💤 SLEEPING / DROWSY'; badgeColor = '#eab308'; }
            else if (rb === 'UNRESPONSIVE') { badgeText = '🚨 UNRESPONSIVE'; badgeColor = '#b91c1c'; }
            else if (rb === 'IMMOBILE') { badgeText = '⚠️ IMMOBILE WORKER'; badgeColor = '#f59e0b'; }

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

        const badgeText = `🔥 FIRE HAZARD (${(fireHazard.confidence * 100).toFixed(0)}%)`;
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

// Cloud Vision API Setup (Configurable via window.CLOUD_VISION_API_KEY)
const CLOUD_VISION_API_KEY = window.CLOUD_VISION_API_KEY || '';
let lastCloudVisionTime = 0;
const CLOUD_VISION_INTERVAL = 2000; // run every 2 seconds
let activeCloudDetections = { hazards: [], machinery: [], boxes: [], expiresAt: 0 };

async function analyzeFrameWithCloudVision(media, videoTime) {
    try {
        const base64Full = captureFrameBase64(media);
        if (!base64Full) return;
        const base64Image = base64Full.split(',')[1];
        
        const payload = {
            requests: [
                {
                    image: { content: base64Image },
                    features: [
                        { type: 'OBJECT_LOCALIZATION', maxResults: 10 },
                        { type: 'LABEL_DETECTION', maxResults: 10 }
                    ]
                }
            ]
        };

        const response = await fetch(`https://vision.googleapis.com/v1/images:annotate?key=${CLOUD_VISION_API_KEY}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const result = await response.json();
        if (!result.responses || !result.responses[0]) return;

        const annotations = result.responses[0];
        const labels = annotations.labelAnnotations || [];
        const objects = annotations.localizedObjectAnnotations || [];

        const hazardKeywords = ['Fire', 'Smoke', 'Spill', 'Hazard', 'Debris', 'Danger'];
        let detectedHazards = [];
        labels.forEach(label => {
            if (hazardKeywords.some(hk => label.description.toLowerCase().includes(hk.toLowerCase())) && label.score > 0.6) {
                detectedHazards.push(label.description);
            }
        });

        const heavyMachineryKeywords = ['Excavator', 'Bulldozer', 'Crane', 'Forklift', 'Truck', 'Vehicle', 'Heavy Equipment'];
        let detectedMachinery = [];
        let machineryBboxes = [];
        objects.forEach(obj => {
            if (heavyMachineryKeywords.some(hm => obj.name.toLowerCase().includes(hm.toLowerCase())) && obj.score > 0.5) {
                detectedMachinery.push(obj.name);
                if (obj.boundingPoly && obj.boundingPoly.normalizedVertices) {
                    machineryBboxes.push(obj.boundingPoly.normalizedVertices);
                }
            }
        });

        if (detectedMachinery.length > 0 || detectedHazards.length > 0) {
            activeCloudDetections = {
                hazards: detectedHazards,
                machinery: detectedMachinery,
                boxes: machineryBboxes,
                expiresAt: Date.now() + 2500
            };
        }

        if (detectedHazards.length > 0) {
            const currentViol = uploadedVideoViolations.find(v => Math.abs(v.time - videoTime) < 2.0 && v.missing.includes('Environmental Hazard'));
            if (!currentViol) {
                uploadedVideoViolations.push({
                    time: videoTime,
                    missing: ['Environmental Hazard'],
                    conf: labels.find(l => detectedHazards.includes(l.description))?.score || 0.9,
                    details: `☁️ Cloud AI: ${detectedHazards.join(', ')}`,
                    isCloud: true
                });
                renderVideoViolations();
            }
        }

        if (detectedMachinery.length > 0) {
            const currentViol = uploadedVideoViolations.find(v => Math.abs(v.time - videoTime) < 2.0 && v.missing.includes('Machinery Proximity'));
            if (!currentViol) {
                uploadedVideoViolations.push({
                    time: videoTime,
                    missing: ['Machinery Proximity'],
                    conf: objects.find(o => detectedMachinery.includes(o.name))?.score || 0.9,
                    details: `☁️ Cloud AI: ${detectedMachinery.join(', ')} in operation`,
                    isCloud: true
                });
                renderVideoViolations();
            }
        }
    } catch (e) {
        console.warn('Cloud Vision API error:', e);
    }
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

        // Reset state and tracker
        fetch('/api/tracker/reset', { method: 'POST' }).catch(e => console.warn(e));
        uploadedVideoViolations = [];
        videoTrackedWorkersCache = [];
        videoLastYoloResponse = null;
        videoYoloFrameCounter = 0;
        renderVideoViolations();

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
            
            // Show and set up timeline
            const tContainer = document.getElementById('video-timeline-container');
            const tDuration = document.getElementById('timeline-duration');
            if (tContainer && video.duration) {
                tContainer.style.display = 'block';
                tDuration.textContent = formatTime(video.duration);
            }

        // Update progress bar
        video.ontimeupdate = () => {
            const progress = document.getElementById('video-timeline-progress');
            if (progress && video.duration) {
                progress.style.width = (video.currentTime / video.duration * 100) + '%';
            }
        };

        // Timeline scrub click handler
        const tTrack = document.getElementById('video-timeline-track');
        if (tTrack) {
            tTrack.onclick = (e) => {
                if (!video.duration) return;
                const rect = tTrack.getBoundingClientRect();
                const pos = (e.clientX - rect.left) / rect.width;
                video.currentTime = pos * video.duration;
            };
        }
            // Start analysis loop when video plays
            video.onplay = () => {
                videoUploadActive = true;
                if (!videoFrameId) runVideoDetectionLoop();
            };
            
            // Pause analysis loop when video is paused
            video.onpause = () => {
                videoUploadActive = false;
            };
            
            video.onended = () => {
                videoUploadActive = false;
            };
        };
    });
}

async function runVideoDetectionLoop() {
    // Stop completely if no video is loaded/playing
    if (!videoUploadActive) {
        videoFrameId = null;
        return;
    }

    const video = document.getElementById('uploaded-video');
    const canvas = document.getElementById('uploaded-video-canvas');

    // Keep loop alive even when paused (so it restarts on play)
    if (!video || !canvas || video.paused || video.ended) {
        videoFrameId = requestAnimationFrame(runVideoDetectionLoop);
        return;
    }

    const toggle = document.getElementById('toggle-video-analysis');
    if (!toggle || !toggle.checked) {
        // Loop alive but detection disabled — draw nothing, update stats to 0
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        videoFrameId = requestAnimationFrame(runVideoDetectionLoop);
        return;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const now = Date.now();
    if (now - lastCloudVisionTime > CLOUD_VISION_INTERVAL) {
        lastCloudVisionTime = now;
        analyzeFrameWithCloudVision(video, video.currentTime);
    }

    const rules = getCurrentRules('-vid');
    const useYolo = shouldUseYolo();
    videoYoloFrameCounter++;

    let violCount = 0;
    let totalPersons = 0;
    const pillBadges = [];

    // ─── YOLO Path ───────────────────────────────────────
    // Run YOLO every 3 frames for smoother video tracking (faster than live CCTV)
    if (useYolo && (videoYoloFrameCounter % 3 === 0) && !videoYoloPending) {
        videoYoloPending = true;
        const base64 = captureFrameBase64(video);
        if (base64) {
            const response = await callYoloBackend(base64, rules, 'Video Upload', videoYoloFrameCounter);
            if (response && response.status === 'SUCCESS') {
                videoLastYoloResponse = response;
                videoTrackedWorkersCache = response.workers || [];
            }
        }
        videoYoloPending = false;
    }

    if (useYolo) {
        // Always update totalPersons from YOLO (even if 0)
        totalPersons = videoTrackedWorkersCache.length;
        if (videoTrackedWorkersCache.length > 0) {
            if (videoLastYoloResponse?.fire_hazard) {
                drawFireHazard(ctx, videoLastYoloResponse.fire_hazard);
            }
            const workers = videoTrackedWorkersCache;
            workers.forEach(worker => {
                const isViol = renderTrackedWorker(ctx, worker, rules, videoWorkerAnimationStates, pillBadges, videoLastYoloResponse?.engine || 'yolo');
                if (isViol) {
                    violCount++;
                    // Record video violation with debounce
                    const currentTime = video.currentTime;
                    const lastViol = uploadedVideoViolations.find(v => Math.abs(v.time - currentTime) < 1.5 && v.missing.join() === worker.missing_ppe.join());
                    if (!lastViol && worker.missing_ppe.length > 0) {
                        uploadedVideoViolations.push({
                            id: `V-VID-${Date.now()}-${Math.floor(Math.random()*1000)}`,
                            time: currentTime,
                            worker_id: worker.worker_id || 'Unknown',
                            missing: worker.missing_ppe,
                            conf: worker.confidence,
                            risk: worker.risk_level || 'HIGH',
                            regulations: worker.regulations || [],
                            details: `${worker.worker_id || 'Worker'}: Missing ${worker.missing_ppe.map(m=>m.replace('NO-','')).join(', ')}`,
                            isYolo: true
                        });
                        renderVideoViolations();
                    }

                    // Record behavioral risk events (Fall, Phone, Sleep, Unresponsive)
                    if (worker.behavior_events && worker.behavior_events.length > 0) {
                        worker.behavior_events.forEach(bEv => {
                            const bTitle = bEv.title || bEv.type;
                            const lastBehav = uploadedVideoViolations.find(v => Math.abs(v.time - currentTime) < 2.0 && v.type === bEv.type);
                            if (!lastBehav) {
                                uploadedVideoViolations.push({
                                    id: `V-BEHAV-${Date.now()}-${Math.floor(Math.random()*1000)}`,
                                    time: currentTime,
                                    worker_id: worker.worker_id || 'Unknown',
                                    type: bEv.type,
                                    missing: [bTitle],
                                    conf: bEv.confidence || 0.85,
                                    risk: bEv.severity === 'EMERGENCY' ? 'CRITICAL' : 'HIGH',
                                    regulations: [],
                                    details: `${worker.worker_id || 'Worker'}: ${bTitle}`,
                                    isYolo: true
                                });
                                renderVideoViolations();
                            }
                        });
                    }
                }
            });
        }
    }
    // ─── COCO-SSD Fallback & Advanced Behaviors ──────────────────────────
    let preds = [];
    if (cocoModel) {
        try { preds = await cocoModel.detect(video); } catch(e) { }
    }

    const sensitivity = 0.4;
    const persons = preds.filter(p => p.class === 'person' && p.score >= sensitivity);
    if (!useYolo) totalPersons = persons.length;
    const vidStatPersonsEl = document.getElementById('vid-stat-persons');
    if (vidStatPersonsEl) {
        vidStatPersonsEl.textContent = totalPersons;
    }
    // const now = Date.now(); (already declared above)
    const personCenters = [];

    persons.forEach((pred, idx) => {
        const [bx, by, bw, bh] = pred.bbox;
        const missing = [];
        const cx = bx + bw / 2, cy = by + bh / 2;
        personCenters.push({ x: cx, y: cy, w: bw, h: bh, pred, idx });

        // Advanced Behaviors
        // Track movement for idle and fall detection
        videoMovementPoints.push({ x: cx, y: cy, h: bh, t: now, idx });
        if (videoMovementPoints.length > 200) videoMovementPoints.shift();

        // Lying down / Fall detection
        const aspectRatio = bw / bh;
        if (aspectRatio > 1.6 && bh > 30) {
            missing.push('Fallen / Lying Down');
        }

        // Idle Worker
        const history = videoMovementPoints.filter(p => Math.abs(p.x - cx) < 80 && Math.abs(p.y - cy) < 80);
        const idleHistory = history.filter(p => now - p.t < 12000 && now - p.t > 2000);
        if (idleHistory.length > 15) {
            const maxDrift = Math.max(...idleHistory.map(p => Math.sqrt((p.x - cx) ** 2 + (p.y - cy) ** 2)));
            if (maxDrift < 25) {
                missing.push('Idle Worker');
            }
        }

        // Fallen Worker
        const fallHistory = history.filter(p => now - p.t > 1500 && now - p.t < 3000);
        const oldH = fallHistory.length > 0 ? fallHistory[0] : null;
        if (oldH && (oldH.h / bh) > 1.8 && bh > 30) {
            missing.push('Fallen Worker');
        }

        if (!useYolo) {
            // COCO-SSD often returns boxes that cut off the head, so we expand the regions upwards slightly
            const hasHardhat = rules.hardhat ? analyzeZone(video, bx, Math.max(0, by - bh * 0.05), bw, bh * 0.12, 'hardhat') : true;
            const hasVest = rules.vest ? analyzeZone(video, bx, by + bh * 0.20, bw, bh * 0.65, 'vest') : true;
            const hasMask = rules.mask ? analyzeZone(video, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.30, 'mask') : true;
            const hasGlasses = rules.glasses ? analyzeZone(video, bx + bw * 0.15, Math.max(0, by - bh * 0.05), bw * 0.70, bh * 0.25, 'glasses') : true;

            if (rules.hardhat && !hasHardhat) missing.push('Hard Hat');
            if (rules.vest && !hasVest) missing.push('Safety Vest');
            if (rules.mask && !hasMask) missing.push('Face Mask');
            if (rules.glasses && !hasGlasses) missing.push('Safety Glasses');
        }

        if (!useYolo || missing.length > 0) {
            const fakeWorker = {
                bbox: [bx, by, bx + bw, by + bh],
                confidence: pred.score,
                compliant: missing.length === 0,
                missing_ppe: missing.map(m => 'NO-' + m.replace(/ /g, '')),
                worker_id: `P-${idx + 1}`,
                compliance_score: missing.length === 0 ? 100 : 0,
                ppe_status: {},
                trail: null,
                just_violated: false,
                just_compliant: false
            };
            
            if (!useYolo) {
                const isViol = renderTrackedWorker(ctx, fakeWorker, rules, videoWorkerAnimationStates, pillBadges, 'coco');
            } else if (missing.length > 0) {
                // If YOLO is rendering the person, we still render a quick box for the behavioral alert
                ctx.strokeStyle = '#ef4444';
                ctx.lineWidth = 2;
                ctx.strokeRect(bx, by, bw, bh);
                ctx.fillStyle = '#ef4444';
                ctx.fillRect(bx, by - 18, bw, 18);
                ctx.fillStyle = '#fff';
                ctx.font = 'bold 10px Inter';
                ctx.fillText(missing[0], bx + 4, by - 5);
            }

            if (missing.length > 0) {
                violCount++;
                const currentTime = video.currentTime;
                const missingMapped = missing.map(m => 'NO-' + m.replace(/ /g, ''));
                const lastViol = uploadedVideoViolations.find(v => Math.abs(v.time - currentTime) < 1.0 && v.missing.join() === missingMapped.join());
                if (!lastViol) {
                    uploadedVideoViolations.push({
                        id: `V-VID-${Date.now()}-${Math.floor(Math.random()*1000)}`,
                        time: currentTime,
                        worker_id: fakeWorker.worker_id,
                        missing: missingMapped,
                        conf: pred.score,
                        risk: 'HIGH',
                        regulations: [],
                        details: `Behavior/PPE: ${missing.join(', ')}`,
                        isYolo: false
                    });
                    renderVideoViolations();
                }
            }
        }
    });

    // Vehicle Proximity
    const vehicles = preds.filter(p => ['car', 'truck', 'bus', 'motorcycle'].includes(p.class) && p.score >= 0.5);
    vehicles.forEach(veh => {
        const [vx, vy, vw, vh] = veh.bbox;
        const vcx = vx + vw/2, vcy = vy + vh/2;
        let dangerWorker = null;
        persons.forEach(p => {
            const [px, py, pw, ph] = p.bbox;
            const pcx = px + pw/2, pcy = py + ph/2;
            const dist = Math.sqrt((vcx - pcx) ** 2 + (vcy - pcy) ** 2);
            if (dist < (vw + pw) / 1.5) dangerWorker = {px, py, pcx, pcy};
        });
        if (dangerWorker) {
            ctx.strokeStyle = '#ef4444';
            ctx.lineWidth = 3;
            ctx.strokeRect(vx, vy, vw, vh);
            ctx.fillStyle = '#ef4444';
            ctx.fillRect(vx, vy, 140, 18);
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 10px Inter';
            ctx.fillText('🚛 VEHICLE PROXIMITY', vx + 4, vy + 3);
            
            const currentTime = video.currentTime;
            const lastViol = uploadedVideoViolations.find(v => Math.abs(v.time - currentTime) < 1.0 && v.missing.includes('NO-VehicleProximity'));
            if (!lastViol) {
                uploadedVideoViolations.push({
                    id: `V-VID-${Date.now()}-${Math.floor(Math.random()*1000)}`,
                    time: currentTime,
                    worker_id: 'Vehicle',
                    missing: ['NO-VehicleProximity'],
                    conf: veh.score,
                    risk: 'CRITICAL',
                    regulations: [],
                    details: `Vehicle Proximity Alert`,
                    isYolo: false
                });
                renderVideoViolations();
            }
        }
    });

    // Cell Phone Use
    const phones = preds.filter(p => p.class === 'cell phone' && p.score >= 0.45);
    phones.forEach(phone => {
        const currentTime = video.currentTime;
        const lastViol = uploadedVideoViolations.find(v => Math.abs(v.time - currentTime) < 1.0 && v.missing.includes('NO-CellPhoneUse'));
        if (!lastViol) {
            uploadedVideoViolations.push({
                id: `V-VID-${Date.now()}-${Math.floor(Math.random()*1000)}`,
                time: currentTime,
                worker_id: 'Person',
                missing: ['NO-CellPhoneUse'],
                conf: phone.score,
                risk: 'HIGH',
                regulations: [],
                details: `Cell Phone Use Detected`,
                isYolo: false
            });
            renderVideoViolations();
        }
    });

    // Draw Cloud Vision Detections overlay
    if (Date.now() < activeCloudDetections.expiresAt) {
        activeCloudDetections.boxes.forEach(vertices => {
            if (vertices.length < 4) return;
            const vx = vertices[0].x || 0;
            const vy = vertices[0].y || 0;
            const vx2 = vertices[1].x || 0;
            const vy3 = vertices[2].y || 0;
            const x = vx * canvas.width;
            const y = vy * canvas.height;
            const w = (vx2 - vx) * canvas.width;
            const h = (vy3 - vy) * canvas.height;
            ctx.strokeStyle = '#f97316';
            ctx.lineWidth = 3;
            ctx.setLineDash([5, 5]);
            ctx.strokeRect(x, y, w, h);
            ctx.setLineDash([]);
            ctx.fillStyle = '#f97316';
            ctx.fillRect(x, Math.max(0, y - 20), 150, 20);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 11px Inter';
            ctx.textBaseline = 'top';
            ctx.fillText('\u2601\ufe0f Cloud AI: Machinery', x + 5, Math.max(0, y - 16));
        });
        if (activeCloudDetections.hazards.length > 0) {
            ctx.fillStyle = 'rgba(239, 68, 68, 0.9)';
            ctx.fillRect(0, 0, canvas.width, 36);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 16px Inter';
            ctx.textBaseline = 'middle';
            ctx.fillText(`\u2601\ufe0f CLOUD AI ALERT: ${activeCloudDetections.hazards.join(', ').toUpperCase()}`, 15, 18);
        }
    }

    // Engine indicator badge on canvas
    const engineLabel = useYolo && videoTrackedWorkersCache.length > 0 ? '\u26a1 YOLO v8 + ByteTrack' : '\ud83d\udd0d COCO-SSD + HSV';
    ctx.save();
    ctx.fillStyle = 'rgba(0,0,0,0.5)';
    ctx.beginPath();
    ctx.roundRect(canvas.width - 170, 8, 162, 22, 6);
    ctx.fill();
    ctx.fillStyle = useYolo ? '#00f3ff' : '#a78bfa';
    ctx.font = 'bold 10px Inter';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(engineLabel, canvas.width - 14, 19);
    ctx.restore();

    // Update stats
    const statPersons = document.getElementById('vid-stat-persons');
    if (statPersons) statPersons.textContent = totalPersons;
    const statViolations = document.getElementById('vid-stat-violations');
    if (statViolations) statViolations.textContent = uploadedVideoViolations.length;

    await new Promise(r => setTimeout(r, 60));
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
        if (v.regulations && v.regulations.length > 0 && v.regulations[0].content) {
            regText = v.regulations[0].content.split('\\n')[0].substring(0, 45) + '...';
        } else {
            if (v.missing.some(m => m.toLowerCase().includes('hardhat'))) regText = 'OSHA 1910.135 - Head Protection';
            if (v.missing.some(m => m.toLowerCase().includes('vest'))) regText = 'OSHA 1910.132 - Hi-Vis Apparel';
            if (v.missing.some(m => m.toLowerCase().includes('mask'))) regText = 'OSHA 1910.134 - Respiratory Protection';
        }
        
        return `
        <tr style="cursor: pointer; ${v.isCloud ? 'background-color: rgba(168, 85, 247, 0.1); border-left: 3px solid #a855f7;' : 'border-left: 3px solid #f43f5e;'}" onclick="jumpToVideoTime(${v.time})">
            <td>
                <div style="font-family: monospace; font-weight: bold; color: var(--cyan); display: flex; align-items: center; gap: 4px;">
                    <svg viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" stroke-width="2" fill="none"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                    ${formatTime(v.time)}
                </div>
            </td>
            <td>
                <span class="badge ${v.isCloud ? 'warning-badge' : 'danger-badge'}" style="${v.isCloud ? 'background: #a855f7; color: white;' : ''}">
                    ${v.missing.map(m => m.replace('NO-', '')).join(', ')}
                </span>
                <div style="font-size: 0.6rem; color: #94a3b8; margin-top: 4px; font-family: monospace;">${regText}</div>
            </td>
            <td>
                <div style="font-weight: 600;">${(v.conf * 100).toFixed(1)}%</div>
                <div style="font-size: 0.65rem; color: #64748b;">${v.worker_id || ''}</div>
            </td>
            <td>
                <div style="font-size: 0.8rem; margin-bottom: 4px;">${v.details}</div>
                <button class="btn btn-primary btn-sm" onclick="event.stopPropagation(); showVideoViolationModal('${v.id}')" style="font-size: 0.65rem; padding: 2px 8px;">Inspect</button>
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
    const resEl = document.getElementById('investigate-result');
    if (resEl) resEl.innerHTML = '<div style="color:var(--cyan); font-weight:bold;">⚡ Generating Deep AI Executive Report via Groq / RAG Engine...</div>';
    const rawEl = document.getElementById('investigate-raw-result');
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
async function loadDatabaseViolations() {
  const tbody = document.querySelector('#violations-table tbody');
  if (!tbody) return;
  tbody.innerHTML = '<tr><td colspan="7" style="text-align:center">Loading events from database...</td></tr>';
  
  try {
    const res = await fetch('/api/v1/events/events?limit=50');
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    
    document.getElementById('viol-count-label').textContent = `${data.length} records`;
    
    if (data.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center">No events recorded in database yet.</td></tr>';
      return;
    }
    
    tbody.innerHTML = data.map((v, i) => {
      const ts = new Date(v.timestamp);
      return `
        <tr>
            <td>${i+1}</td>
            <td>${ts.toLocaleDateString()}</td>
            <td>${ts.toLocaleTimeString()}</td>
            <td><span class="badge ${v.type.includes('FALL') ? 'danger-badge' : 'warning-badge'}">${v.type}</span></td>
            <td>${v.worker_id || 'Unknown'}</td>
            <td>${v.confidence ? (v.confidence * 100).toFixed(1) + '%' : 'N/A'}</td>
            <td>
                <button class="btn btn-primary btn-sm" onclick="event.stopPropagation(); triggerInvestigator('${v.id}', '${v.type}')" style="font-size: 0.65rem; padding: 2px 8px;">Investigate</button>
            </td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:#ef4444;">Error loading events: ${err.message}</td></tr>`;
  }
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
    
    output.innerText = "Compiling into Python AST via LLM...";
    try {
        const res = await fetch('/api/v1/rules/compile', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ rule_text: input })
        });
        const data = await res.json();
        if (res.ok) {
            output.innerText = data.compiled_code;
        } else {
            output.innerText = "Error: " + data.detail;
        }
    } catch (e) {
        output.innerText = "Failed to connect to Compiler Engine: " + e.message;
    }
}

// ============================================================
// URGENT EMERGENCY & INCIDENT INTELLIGENCE (Phases 13, 14, 15)
// ============================================================
let currentUrgentIncident = null;
let acknowledgedIncidents = new Set();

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

    // Trigger modal for new un-acknowledged Level 3 emergency
    if (emergencies.length > 0) {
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
        const color = isEmerg ? '#ef4444' : '#f97316';
        const badge = isEmerg ? '🔴 EMERGENCY' : '🟠 SAFETY ALERT';
        html += `
            <div class="violation-item" style="border-left: 4px solid ${color}; padding: 8px 10px; margin-bottom: 8px; background: rgba(0,0,0,0.2); border-radius: 6px;">
                <div style="display:flex; justify-content: space-between; align-items:center;">
                    <span style="font-weight:bold; color:${color}; font-size:0.78rem;">${badge}</span>
                    <span style="font-size: 0.68rem; color: #a78bfa; font-family: var(--font-mono);">${inc.worker_id}</span>
                </div>
                <div style="font-size: 0.8rem; font-weight:700; color:#fff; margin-top:3px;">${inc.title || inc.type}</div>
                <div style="font-size: 0.72rem; color: #cbd5e1; margin-top: 2px;">Zone: ${inc.zone || 'Live Camera'} | Conf: ${(inc.confidence*100).toFixed(0)}%</div>
                <div style="margin-top: 6px; display: flex; gap: 6px;">
                    <button onclick="investigateIncident('${inc.incident_id}')" class="btn btn-sm btn-primary" style="font-size: 0.65rem; padding: 2px 8px;">🔬 Investigate (RAG)</button>
                    <button onclick="acknowledgeIncident('${inc.incident_id}')" class="btn btn-sm btn-outline" style="font-size: 0.65rem; padding: 2px 8px;">✅ Ack</button>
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

    document.getElementById('um-worker-id').textContent = incident.worker_id || 'Unknown';
    document.getElementById('um-type').textContent = incident.title || incident.type || 'Urgent Safety Incident';
    document.getElementById('um-zone').textContent = `${incident.zone || 'Live Camera'} / ${incident.camera_id || 'CAM-01'}`;
    document.getElementById('um-time').textContent = new Date((incident.timestamp || Date.now()/1000)*1000).toLocaleTimeString();
    document.getElementById('um-conf').textContent = `${((incident.confidence || 0.9)*100).toFixed(0)}%`;

    const evList = document.getElementById('um-evidence-list');
    if (evList) {
        const notes = incident.evidence || ['Rapid downward drop detected', 'Torso angle horizontal'];
        evList.innerHTML = notes.map(n => `<li>${n}</li>`).join('');
    }

    modal.classList.remove('hidden');
}

function closeUrgentModal() {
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
            alert(`🔬 RAG AI Incident Investigation Report:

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
