"""
YOLOv8 PPE Detection Engine with CLAHE Preprocessing & Per-Class NMS Tuning.

Replaces HSV color-based detection as the primary detector.
Falls back to HSV analysis from ppe_analyzer.py as a secondary signal
when YOLO detects a person but can't classify PPE items.
"""
import base64
import io
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from icsi.inference_device import coco_model_name, predict_kwargs

logger = logging.getLogger("icsi.yolo_detector")

# ── PPE class mapping (Roboflow PPE model outputs) ──────────────────────────
# Common class names across popular Roboflow PPE YOLOv8 models:
PPE_CLASS_MAP = {
    # ── Positive detections (PPE present) ────────────────────────────────────
    # Hard hats / helmets
    "hardhat": "hardhat",
    "hard hat": "hardhat",
    "helmet": "hardhat",
    "Hard-Hat": "hardhat",
    "Hardhat": "hardhat",
    "Safety Helmet": "hardhat",
    "Protective Helm": "hardhat",   # keremberke/construction-safety

    # Safety vests / jackets
    "vest": "vest",
    "safety vest": "vest",
    "safety-vest": "vest",
    "Safety Vest": "vest",
    "Vest": "vest",
    "hi-vis": "vest",
    "Jacket": "vest",               # keremberke model: hi-vis jacket = vest
    "Safety Jacket": "vest",

    # Masks / respirators
    "mask": "mask",
    "face mask": "mask",
    "Mask": "mask",
    "Face Mask": "mask",
    "respirator": "mask",
    "Dust Mask": "mask",            # keremberke model
    "face shield": "mask",
    "Shield": "mask",               # keremberke model: face shield

    # Eye protection
    "glasses": "glasses",
    "safety glasses": "glasses",
    "goggles": "glasses",
    "Goggles": "glasses",
    "Safety Glasses": "glasses",
    "Eye Wear": "glasses",          # keremberke model

    # ── Negative detections (PPE missing) ────────────────────────────────────
    "no-hardhat": "no_hardhat",
    "NO-Hardhat": "no_hardhat",
    "no hardhat": "no_hardhat",
    "No-Hardhat": "no_hardhat",
    "NO-Hard-Hat": "no_hardhat",
    "no helmet": "no_hardhat",
    "No-Helmet": "no_hardhat",

    "no-vest": "no_vest",
    "NO-Safety Vest": "no_vest",
    "no vest": "no_vest",
    "No-Vest": "no_vest",
    "NO-Vest": "no_vest",
    "no-safety vest": "no_vest",
    "No-Safety-Vest": "no_vest",

    "no-mask": "no_mask",
    "NO-Mask": "no_mask",
    "no mask": "no_mask",
    "No-Mask": "no_mask",

    "no-glasses": "no_glasses",
    "NO-Glasses": "no_glasses",
    "no glasses": "no_glasses",
    "No-Goggles": "no_glasses",

    # ── Person & Objects ─────────────────────────────────────────────────────
    "person": "person",
    "Person": "person",
    "worker": "person",
    "Worker": "person",

    # Boots / Footwear
    "Boots": "boots",
    "boots": "boots",
    "shoes": "boots",
    "Shoes": "boots",
    "footwear": "boots",

    # Hearing protection
    "Ear-protection": "ear_protection",
    "ear-protection": "ear_protection",
    "ear protection": "ear_protection",
    "hearing protection": "ear_protection",

    # Gloves / Hand protection
    "gloves": "gloves",
    "Gloves": "gloves",

    # Cell phone
    "cell phone": "cell_phone",
    "mobile phone": "cell_phone",
    "phone": "cell_phone",
    "Cell Phone": "cell_phone",
    "mobile_phone": "cell_phone",
}

# Per-class confidence thresholds
CLASS_CONFIDENCE_THRESHOLDS = {
    "hardhat": 0.15,
    "no_hardhat": 0.15,
    "vest": 0.15,
    "no_vest": 0.15,
    "mask": 0.15,
    "no_mask": 0.15,
    "glasses": 0.20,
    "no_glasses": 0.20,
    "boots": 0.20,
    "gloves": 0.20,
    "ear_protection": 0.20,
    "cell_phone": 0.25,
    "person": 0.35,
}

PHONE_MIN_CONF = 0.40

# COCO secondary model: person boxes supplement the PPE model's Person class.
COCO_PERSON_CLASS = 0
COCO_PHONE_CLASS = 67
COCO_PERSON_MIN_CONF = 0.45
COCO_PERSON_MERGE_IOU = 0.30

# Rule keys that are wearable PPE. Other rule keys (e.g. "cell_phone") enable extra
# detectors and must never be treated as a missing PPE item.
PPE_RULE_TYPES = ("hardhat", "vest", "mask", "glasses")
PPE_LABELS = {"hardhat": "HardHat", "vest": "SafetyVest", "mask": "FaceMask", "glasses": "SafetyGlasses"}

# A "missing PPE" (negative-class) detection below this confidence is weak evidence: on the
# bundled test footage true NO-Mask / NO-Hardhat detections have median conf 0.63-0.74,
# while false ones (e.g. dark cloth masks, red hardhats) sit around 0.27-0.28.
PPE_STRONG_NEGATIVE_CONF = 0.40
PPE_WEAK_EVIDENCE_SCALE = 0.5
# Face masks are small and the model often reads dark cloth masks as "NO-Mask" (on the bundled
# vest clip 22% of those false detections reach 0.5, while true ones on the mask clip have p10 0.56).
# For masks only confident negatives count, and weak ones carry no evidence of absence at all:
# replayed through the tracker this removes ~60% of the false mask frames and keeps true ones.
PPE_STRONG_NEGATIVE_CONF_BY_ITEM = {"mask": 0.50}
PPE_WEAK_EVIDENCE_SCALE_BY_ITEM = {"mask": 0.0}
PPE_HSV_EVIDENCE_SCALE = 0.3

# OSHA standard references for each PPE type
PPE_OSHA_REFS = {
    "hardhat": "OSHA 1910.135 / ANSI Z89.1",
    "vest": "OSHA 1910.132 / ANSI/ISEA 107",
    "mask": "OSHA 1910.134",
    "glasses": "OSHA 1910.133 / ANSI Z87.1",
}


class YOLODetector:
    """
    YOLOv8-based PPE detector with:
    - CLAHE adaptive histogram equalization preprocessing
    - Per-class NMS confidence thresholding
    - HSV fallback fusion from ppe_analyzer
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.model_loaded = False
        self.model_name = "yolov8n-ppe"
        self._cv2 = None
        self._load_cv2()
        self._load_model(model_path)

    def _load_cv2(self):
        """Load OpenCV for CLAHE preprocessing."""
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            logger.warning("opencv-python not installed. CLAHE preprocessing disabled.")
            self._cv2 = None

    def _load_model(self, model_path: Optional[str] = None):
        """
        Load YOLOv8 PPE model. Priority:
        1. Explicit model_path argument
        2. Any .pt file in icsi/models/ directory
        3. Auto-download keremberke/yolov8n-construction-safety from HuggingFace
        4. Fall back to base yolov8n.pt (person detection only)
        """
        try:
            from ultralytics import YOLO

            # ── Priority 1: Explicit model path ─────────────────────────────
            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
                self.model_loaded = True
                self.model_name = os.path.basename(model_path)
                logger.info(f"Loaded YOLO model from: {model_path}")
                return

            # ── Priority 1.5: Model Registry ─────────────────────────────
            registry_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "training",
            "registry_meta.json",
        )
            if os.path.exists(registry_path):
                try:
                    import json
                    with open(registry_path, 'r') as f:
                        registry_data = json.load(f)
                    active_path = registry_data.get("active_model_path")
                    if active_path and os.path.exists(active_path) and not active_path == "yolov8n.pt":
                        self.model = YOLO(active_path)
                        self.model_loaded = True
                        self.model_name = f"{os.path.basename(active_path)} (registry)"
                        logger.info(f"Loaded YOLO model from registry: {active_path}")
                        return
                except Exception as reg_err:
                    logger.warning(f"Failed to load model from registry: {reg_err}")


            # ── Priority 2: Cached local model in icsi/models/ ──────────────
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
            os.makedirs(models_dir, exist_ok=True)
            local_models = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
            if local_models:
                local_path = os.path.join(models_dir, local_models[0])
                self.model = YOLO(local_path)
                self.model_loaded = True
                self.model_name = local_models[0]
                logger.info(f"Loaded cached YOLO model: {local_path}")
                return

            # ── Priority 3: Download PPE-specific model from HuggingFace ────
            ppe_model_url = (
                "https://huggingface.co/Hansung-Cho/yolov8-ppe-detection/resolve/main/best.pt"
            )
            cached_ppe_path = os.path.join(models_dir, "ppe_construction_safety.pt")
            try:
                logger.info("Attempting to download PPE-specific model from HuggingFace…")
                import urllib.request
                urllib.request.urlretrieve(ppe_model_url, cached_ppe_path)
                self.model = YOLO(cached_ppe_path)
                self.model_loaded = True
                self.model_name = "ppe_construction_safety.pt (Hansung-Cho/yolov8)"
                logger.info("✅ PPE-specific model downloaded and loaded successfully!")
                return
            except Exception as dl_err:
                logger.warning(f"PPE model download failed ({dl_err}). Falling back to base model.")
                if os.path.exists(cached_ppe_path):
                    os.remove(cached_ppe_path)

            # ── Priority 4: Base YOLOv8n (person detection only) ─────────────
            logger.warning(
                "Using base yolov8n.pt — PPE items will NOT be detected by YOLO. "
                "HSV color analysis will be used as fallback. "
                "For best accuracy, place a PPE-specific .pt file in icsi/models/"
            )
            self.model = YOLO("yolov8n.pt")
            self.model_loaded = True
            self.model_name = "yolov8n.pt (base — no PPE classes)"

        except ImportError:
            logger.warning("ultralytics not installed. YOLO detection disabled.")
            self.model = None
            self.model_loaded = False
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self.model = None
            self.model_loaded = False

    def apply_clahe(self, image: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        to improve detection under poor factory lighting conditions.
        Operates on the L channel of LAB color space.
        """
        if self._cv2 is None:
            return image

        cv2 = self._cv2
        try:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
            l_enhanced = clahe.apply(l_channel)

            lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
            return enhanced
        except Exception as e:
            logger.warning(f"CLAHE preprocessing failed: {e}")
            return image

    def decode_base64_image(self, base64_str: str) -> Optional[np.ndarray]:
        """Decode a base64-encoded JPEG/PNG image to numpy array (BGR)."""
        try:
            # Strip data URL prefix if present
            if "," in base64_str:
                base64_str = base64_str.split(",", 1)[1]

            img_bytes = base64.b64decode(base64_str)
            nparr = np.frombuffer(img_bytes, np.uint8)

            if self._cv2 is not None:
                image = self._cv2.imdecode(nparr, self._cv2.IMREAD_COLOR)
            else:
                # Fallback using PIL
                from PIL import Image
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                image = np.array(pil_img)[:, :, ::-1]  # RGB → BGR

            return image
        except Exception as e:
            logger.error(f"Image decode failed: {e}")
            return None

    def detect_frame(
        self,
        image: np.ndarray,
        apply_clahe: bool = True,
        clahe_clip: float = 2.0,
        nms_iou: float = 0.45,
        conf: float = 0.10,
        augment: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Run YOLOv8 inference on a single frame.

        Parameters:
            image: Input frame as numpy array (BGR).
            apply_clahe: Whether to apply CLAHE contrast enhancement before inference.
            clahe_clip: Clipping limit for CLAHE equalization.
            nms_iou: Non-maximum suppression IoU threshold.
            conf: Base confidence threshold for model inference prior to per-class filtering.
            augment: Whether to enable Test Time Augmentation (TTA).
        """
        if not self.model_loaded or self.model is None:
            return []

        if not isinstance(image, np.ndarray) or image.size == 0:
            logger.error("Invalid image input: expected non-empty numpy.ndarray.")
            return []

        # Apply CLAHE preprocessing
        if apply_clahe:
            image = self.apply_clahe(image, clip_limit=clahe_clip)

        try:
            results = self.model(
                image,
                conf=conf,
                iou=nms_iou,
                verbose=False,
                imgsz=640,       # Optimized fast-path 640 resolution
                augment=augment, # Test-Time Augmentation (TTA)
                **predict_kwargs(),
            )
        except Exception as e:
            logger.error(f"YOLO inference failed: {e}")
            return []

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            for i in range(len(boxes)):
                raw_class = result.names[int(boxes.cls[i])]
                conf = float(boxes.conf[i])

                # Map to our normalized class name
                mapped_class = PPE_CLASS_MAP.get(raw_class, raw_class.lower().replace(" ", "_"))

                # Per-class confidence thresholding
                threshold = CLASS_CONFIDENCE_THRESHOLDS.get(mapped_class, 0.40)
                if conf < threshold:
                    continue

                # Bounding box in xyxy format
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                x1, y1, x2, y2 = xyxy
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                w = x2 - x1
                h = y2 - y1

                detections.append({
                    "class": mapped_class,
                    "raw_class": raw_class,
                    "confidence": round(conf, 4),
                    "bbox": [round(v, 1) for v in [x1, y1, x2, y2]],
                    "bbox_xywh": [round(v, 1) for v in [cx, cy, w, h]],
                })

        return detections


    def _filter_duplicate_persons(self, persons: List[Dict[str, Any]], iou_thresh: float = 0.65) -> List[Dict[str, Any]]:
        """
        Deduplicate person detections with high bounding box IoU overlap.
        Keeps highest confidence detections. Uses standard IoU so adjacent/kneeling
        workers are preserved as separate persons.
        """
        if not persons:
            return []
        sorted_persons = sorted(persons, key=lambda x: x["confidence"], reverse=True)
        kept = []
        for p in sorted_persons:
            bbox_p = p["bbox"]
            duplicate = False
            for k in kept:
                bbox_k = k["bbox"]
                iou = self._bbox_iou(bbox_p, bbox_k)
                if iou >= iou_thresh:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(p)
        return kept

    def _bbox_iou(self, bbox_a: List[float], bbox_b: List[float]) -> float:
        """Calculate standard Intersection over Union (IoU)."""
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        union = area_a + area_b - intersection

        return intersection / max(union, 1e-6)

    def _load_coco_model(self):
        """Lazily load the COCO model (persons + cell phones). Returns None if unavailable.

        The weights follow icsi.inference_device.coco_model_name(); a missing file is fetched
        from the Ultralytics releases on first use. If that fails (offline), the bundled
        yolov8n.pt is used instead.
        """
        if not hasattr(self, "_coco_model") or self._coco_model is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self._coco_model = False
            self.coco_model_name = None
            names = [coco_model_name()]
            if names[0] != "yolov8n.pt":
                names.append("yolov8n.pt")
            for name in names:
                path = name if os.path.isabs(name) else os.path.join(root, name)
                try:
                    from ultralytics import YOLO
                    self._coco_model = YOLO(path)
                    self.coco_model_name = os.path.basename(path)
                    break
                except Exception as e:
                    logger.warning(f"COCO model {name} could not be loaded: {e}")
        return self._coco_model or None

    def _detect_coco(self, image: np.ndarray, persons: bool, phones: bool) -> List[Dict[str, Any]]:
        """One COCO pass for the requested classes.

        persons: the PPE model's Person class misses people in unusual poses (sitting or lying
                 on the floor, bent over); COCO-trained person boxes fill those gaps.
        phones:  conf PHONE_MIN_CONF; at 0.20-0.35 the COCO "cell phone" class fires on gloved
                 fists, tool handles and pointing hands in the bundled factory footage.
        """
        classes = ([COCO_PERSON_CLASS] if persons else []) + ([COCO_PHONE_CLASS] if phones else [])
        model = self._load_coco_model() if classes else None
        if model is None:
            return []
        min_conf = {COCO_PERSON_CLASS: COCO_PERSON_MIN_CONF, COCO_PHONE_CLASS: PHONE_MIN_CONF}
        try:
            results = model(image, classes=classes, conf=min(min_conf[c] for c in classes), verbose=False, imgsz=640,
                            **predict_kwargs())
        except Exception as e:
            logger.warning(f"COCO secondary detection error: {e}")
            return []
        out = []
        for r in results:
            if r.boxes is None:
                continue
            for i in range(len(r.boxes)):
                cls_id = int(r.boxes.cls[i])
                conf = float(r.boxes.conf[i])
                if conf < min_conf.get(cls_id, 1.0):
                    continue
                x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy().tolist()
                is_person = cls_id == COCO_PERSON_CLASS
                out.append({
                    "class": "person" if is_person else "cell_phone",
                    "raw_class": "person" if is_person else "cell phone",
                    "source": "coco",
                    "confidence": round(conf, 4),
                    "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
                    "bbox_xywh": [round(v, 1) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)],
                })
        return out

    def _detect_cell_phones(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Cell phone objects from the COCO model."""
        return self._detect_coco(image, persons=False, phones=True)

    def _merge_persons(self, primary: List[Dict[str, Any]], extra: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add COCO person boxes that do not overlap a PPE-model person (IoU < COCO_PERSON_MERGE_IOU)."""
        merged = list(primary)
        for p in sorted(extra, key=lambda d: d["confidence"], reverse=True):
            if all(self._bbox_iou(p["bbox"], q["bbox"]) < COCO_PERSON_MERGE_IOU for q in merged):
                merged.append(p)
        return merged

    def analyze_workers(
        self,
        image: np.ndarray,
        rules: Dict[str, bool],
        apply_clahe: bool = True,
    ) -> Dict[str, Any]:
        """
        High-level analysis: detect all objects, then group PPE items
        to the nearest person bounding box.

        Returns:
        {
            "workers": [
                {
                    "bbox": [x1,y1,x2,y2],
                    "confidence": float,
                    "ppe_status": {"hardhat": {"detected": bool, "confidence": float}, ...},
                    "missing_ppe": ["NO-Hardhat", ...],
                    "compliant": bool,
                    "risk_level": "LOW"|"MEDIUM"|"HIGH"|"CRITICAL",
                }
            ],
            "all_detections": [...],
            "summary": {"total_persons": int, "violations": int, "compliant": int, "compliance_pct": float}
        }
        """
        detections = self.detect_frame(image, apply_clahe=apply_clahe)

        coco = self._detect_coco(image, persons=True, phones=bool(rules.get("cell_phone")))
        detections.extend(d for d in coco if d["class"] == "cell_phone")

        # Separate persons from PPE items; COCO persons only fill gaps the PPE model left.
        persons = [d for d in detections if d["class"] == "person"]
        persons = self._merge_persons(persons, [d for d in coco if d["class"] == "person"])
        persons = self._filter_duplicate_persons(persons, iou_thresh=0.45)
        ppe_items = [d for d in detections if d["class"] != "person"]

        # If no persons detected by YOLO, return empty
        if not persons:
            return {
                "workers": [],
                "all_detections": detections,
                "summary": {
                    "total_persons": 0,
                    "violations": 0,
                    "compliant": 0,
                    "compliance_pct": 100.0,
                },
            }

        workers = []
        for p_idx, person in enumerate(persons):
            px1, py1, px2, py2 = person["bbox"]
            pw = px2 - px1
            ph = py2 - py1

            # Initialize PPE status for each rule
            ppe_status = {}
            missing_ppe = []

            ppe_evidence: Dict[str, Dict[str, Any]] = {}
            has_ppe_model = self._has_ppe_classes()

            for ppe_type in PPE_RULE_TYPES:
                if ppe_type not in rules:
                    continue
                if not rules[ppe_type]:
                    ppe_status[ppe_type] = {"detected": True, "confidence": 1.0, "required": False}
                    continue

                best_positive = None
                best_negative = None
                for item in ppe_items:
                    # Expand person bbox by 15% to catch PPE on the edges (e.g. hardhats on top of heads)
                    pw_margin = pw * 0.15
                    ph_margin = ph * 0.15
                    expanded_person_bbox = [px1 - pw_margin, py1 - ph_margin, px2 + pw_margin, py2 + ph_margin]
                    if self._bbox_overlap_ratio(item["bbox"], expanded_person_bbox) < 0.1:
                        continue
                    if item["class"] == ppe_type:
                        if best_positive is None or item["confidence"] > best_positive["confidence"]:
                            best_positive = item
                    elif item["class"] == f"no_{ppe_type}":
                        if best_negative is None or item["confidence"] > best_negative["confidence"]:
                            best_negative = item

                label = f"NO-{PPE_LABELS[ppe_type]}"
                pos_c = best_positive["confidence"] if best_positive else 0.0
                neg_c = best_negative["confidence"] if best_negative else 0.0

                # Signed per-frame evidence for temporal smoothing in the tracker:
                # > 0 means "missing", < 0 means "worn", None means no information this frame.
                if best_positive and pos_c >= neg_c:
                    decision, conf, source = "worn", pos_c, "yolo"
                    evidence = -pos_c
                elif best_negative:
                    strong = neg_c >= PPE_STRONG_NEGATIVE_CONF_BY_ITEM.get(ppe_type, PPE_STRONG_NEGATIVE_CONF)
                    weak_scale = PPE_WEAK_EVIDENCE_SCALE_BY_ITEM.get(ppe_type, PPE_WEAK_EVIDENCE_SCALE)
                    decision, conf, source = ("missing" if strong else "uncertain"), neg_c, "yolo"
                    evidence = (neg_c if strong else neg_c * weak_scale) - pos_c
                else:
                    # YOLO saw neither class: HSV colour analysis as a fallback signal.
                    hsv = self._hsv_fallback(image, person["bbox"], ppe_type)
                    hsv_c = hsv["confidence"] / 100.0
                    source = "hsv_fallback"
                    if hsv["detected"]:
                        decision, conf, evidence = "worn", hsv_c, -max(hsv_c, 0.3)
                    elif has_ppe_model:
                        # A PPE model that sees the person but neither class gives no verdict;
                        # colour absence alone is weak (dark helmets, cloth masks, lighting).
                        decision, conf, evidence = "uncertain", hsv_c, 0.5 * PPE_HSV_EVIDENCE_SCALE
                    else:
                        decision, conf, evidence = "missing", max(hsv_c, 0.5), 0.5

                detected = decision != "missing"
                ppe_status[ppe_type] = {
                    "detected": detected,
                    "confidence": round(conf, 4),
                    "required": True,
                    "source": source,
                    "decision": decision,
                }
                ppe_evidence[ppe_type] = {"label": label, "evidence": round(evidence, 4)}
                if not detected:
                    missing_ppe.append(label)

            compliant = len(missing_ppe) == 0

            # Risk level for PPE non-compliance (Level 1 Routine Violation)
            risk_level = "LOW"
            if missing_ppe:
                if any(not ppe_status.get(t, {}).get("detected", True) for t in ("hardhat", "vest")):
                    risk_level = "HIGH"
                else:
                    risk_level = "MEDIUM"

            has_cell_phone = any(
                item["class"] == "cell_phone" and self._bbox_overlap_ratio(item["bbox"], [px1 - pw*0.15, py1 - ph*0.15, px2 + pw*0.15, py2 + ph*0.15]) > 0.05
                for item in ppe_items
            )

            workers.append({
                "bbox": person["bbox"],
                "bbox_xywh": person["bbox_xywh"],
                "confidence": person["confidence"],
                "ppe_status": ppe_status,
                "missing_ppe": missing_ppe,
                "ppe_evidence": ppe_evidence,
                "compliant": compliant,
                "has_cell_phone": has_cell_phone,
                "risk_level": risk_level,
                "osha_refs": [PPE_OSHA_REFS[t] for t in PPE_RULE_TYPES if not ppe_status.get(t, {}).get("detected", True)],
            })

        total = len(workers)
        violations = sum(1 for w in workers if not w["compliant"])
        compliant_count = total - violations

        return {
            "workers": workers,
            "all_detections": detections,
            "summary": {
                "total_persons": total,
                "violations": violations,
                "compliant": compliant_count,
                "compliance_pct": round((compliant_count / max(total, 1)) * 100, 1),
            },
        }

    def _has_ppe_classes(self) -> bool:
        """
        Check whether the loaded YOLO model has PPE-specific classes.
        A base COCO model (yolov8n.pt) only has general classes like 'person',
        NOT specialized PPE classes like 'hardhat', 'no_hardhat', 'vest', etc.
        Returns True if this is a PPE-specific model, False if it's a base model.
        """
        if not self.model_loaded or self.model is None:
            return False
        try:
            model_classes = set(self.model.names.values())
            ppe_indicators = {
                "hardhat", "hard hat", "Hard-Hat", "Hardhat",
                "no_hardhat", "no hardhat", "No-Hardhat",
                "vest", "safety vest", "Safety Vest",
                "no_vest", "no vest", "No-Vest",
                "mask", "face mask", "Face Mask",
                "no_mask", "no mask", "No-Mask",
                "no-hardhat", "no-vest", "no-mask",
            }
            return bool(model_classes & ppe_indicators)
        except Exception:
            return False

    def _bbox_overlap_ratio(self, bbox_a: List[float], bbox_b: List[float]) -> float:
        """Calculate IoU-like overlap: area of intersection / area of smaller box."""
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        smaller = min(area_a, area_b)

        return intersection / max(smaller, 1e-6)

    def _hsv_fallback(self, image: np.ndarray, person_bbox: List[float], ppe_type: str) -> Dict[str, Any]:
        """
        Use existing HSV color analysis as fallback when YOLO doesn't
        detect a specific PPE item. Crops the relevant body region
        and analyzes pixel colors.
        """
        try:
            from icsi.ppe_analyzer import analyze_zone_pixels

            x1, y1, x2, y2 = [int(v) for v in person_bbox]
            h, w = image.shape[:2]
            pw = x2 - x1
            ph = y2 - y1

            # Define crop regions per PPE type (relative to person bbox)
            # NOTE: hardhat crop is very shallow (top 12%) to avoid capturing face/masks
            regions = {
                "hardhat": (x1 + int(pw * 0.1), y1,                    x1 + int(pw * 0.9), y1 + int(ph * 0.12)),
                "vest":    (x1 + int(pw * 0.1), y1 + int(ph * 0.20), x1 + int(pw * 0.9), y1 + int(ph * 0.68)),
                "mask":    (x1 + int(pw * 0.20),y1 + int(ph * 0.10), x1 + int(pw * 0.80),y1 + int(ph * 0.35)),
                "glasses": (x1 + int(pw * 0.20),y1 + int(ph * 0.08), x1 + int(pw * 0.80),y1 + int(ph * 0.25)),
            }

            if ppe_type not in regions:
                return {"detected": False, "confidence": 0.0}

            rx1, ry1, rx2, ry2 = regions[ppe_type]
            # Clamp to image bounds
            rx1 = max(0, min(rx1, w - 1))
            ry1 = max(0, min(ry1, h - 1))
            rx2 = max(rx1 + 1, min(rx2, w))
            ry2 = max(ry1 + 1, min(ry2, h))

            crop = image[ry1:ry2, rx1:rx2]
            if crop.size == 0:
                return {"detected": False, "confidence": 0.0}

            # Convert BGR crop to RGB pixel list
            rgb_crop = crop[:, :, ::-1]  # BGR → RGB
            pixels = rgb_crop.reshape(-1, 3).tolist()

            # Sample pixels (max 200 to keep it fast)
            if len(pixels) > 200:
                step = len(pixels) // 200
                pixels = pixels[::step]

            result = analyze_zone_pixels(pixels, ppe_type)
            return result

        except Exception as e:
            logger.warning(f"HSV fallback failed for {ppe_type}: {e}")
            return {"detected": False, "confidence": 0.0}


# ── Module-level singleton ──────────────────────────────────────────────────
_detector_instance: Optional[YOLODetector] = None


def warm_up_detector() -> None:
    """Run each detection model once so the first camera frame does not pay for GPU start-up."""
    detector = get_detector()
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    models = [detector.model if detector.model_loaded else None, detector._load_coco_model()]
    for model in [m for m in models if m is not None]:
        try:
            model(blank, verbose=False, imgsz=640, **predict_kwargs())
        except Exception as e:
            logger.warning(f"Detector warm-up skipped: {e}")


def get_detector() -> YOLODetector:
    """Get or create the singleton YOLODetector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = YOLODetector()
    return _detector_instance
