"""
icsi/pose_estimator.py — Human Pose Estimation Layer for ICSI Platform.

Provides body keypoints and spatial orientation analysis for tracked workers.
Associates keypoint structures with ByteTrack Worker IDs (e.g. W-001).
"""
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from icsi.inference_device import predict_kwargs

logger = logging.getLogger("icsi.pose_estimator")

# COCO 17-keypoint index map
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

class PoseEstimator:
    """
    Lightweight pose estimation engine supporting:
    - Ultralytics Pose models (yolov8n-pose / yolo11n-pose)
    - Fallback geometric keypoint estimation when pose model is offline
    """

    def __init__(self, model_path: str = "yolov8n-pose.pt"):
        self.model = None
        self.model_loaded = False
        self.model_path = model_path
        self._init_model()

    def _init_model(self):
        """Attempt to load Ultralytics pose model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            self.model_loaded = True
            logger.info(f"PoseEstimator loaded model: {self.model_path}")
        except Exception as e:
            logger.warning(f"Pose model load notice ({e}). Geometric fallback pose estimator enabled.")
            self.model = None
            self.model_loaded = False

    def estimate_pose(self, image: np.ndarray, worker_bbox: List[float]) -> Dict[str, Any]:
        """
        Estimate 17 COCO pose keypoints for a worker bounding box [x1, y1, x2, y2].

        Returns:
        {
            "keypoints": {"nose": {"x": float, "y": float, "conf": float}, ...},
            "torso_angle_deg": float,      # 0° = upright, 90° = horizontal lying down
            "head_tilt_deg": float,       # head drop angle relative to shoulders
            "is_horizontal": bool,        # True if torso_angle > 60°
            "hip_center": [x, y],
            "shoulder_center": [x, y],
            "height_px": float,
            "width_px": float,
            "aspect_ratio": float,
        }
        """
        x1, y1, x2, y2 = worker_bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        aspect_ratio = w / h

        keypoints = {}
        torso_angle = 0.0

        real_kp_count = 0
        if self.model_loaded and self.model is not None and image is not None and image.size > 0:
            try:
                # Crop region around worker with 10% margin
                img_h, img_w = image.shape[:2]
                pad_w = w * 0.1
                pad_h = h * 0.1
                crop_x1 = max(0, int(x1 - pad_w))
                crop_y1 = max(0, int(y1 - pad_h))
                crop_x2 = min(img_w, int(x2 + pad_w))
                crop_y2 = min(img_h, int(y2 + pad_h))

                crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop.size > 0:
                    results = self.model(crop, verbose=False, conf=0.25, **predict_kwargs())
                    if results and len(results) > 0 and results[0].keypoints is not None:
                        kp_obj = results[0].keypoints
                        if len(kp_obj.data) > 0:
                            pts = kp_obj.data[0].cpu().numpy()  # [17, 3] (x, y, conf)
                            for idx, name in enumerate(COCO_KEYPOINTS):
                                if idx < len(pts):
                                    kx = float(pts[idx][0]) + crop_x1
                                    ky = float(pts[idx][1]) + crop_y1
                                    kc = float(pts[idx][2])
                                    if kc >= 0.25:
                                        real_kp_count += 1
                                    keypoints[name] = {"x": round(kx, 1), "y": round(ky, 1), "conf": round(kc, 2)}
            except Exception as e:
                logger.debug(f"Pose inference crop failed: {e}")

        has_real_pose = (real_kp_count >= 3) if self.model_loaded else True

        # If pose model is not available or keypoints were low confidence, generate geometric keypoint estimates
        if not keypoints or len(keypoints) < 5:
            keypoints = self._generate_geometric_keypoints(x1, y1, x2, y2)

        # Detect upper-body-only close-up / seated framing (shoulders/head visible, hips/knees off-screen)
        def _kp_ok(name: str) -> bool:
            kp = keypoints.get(name)
            return isinstance(kp, dict) and kp.get("conf", 0.0) >= 0.25

        hips_or_knees_ok = any(_kp_ok(k) for k in ("left_hip", "right_hip", "left_knee", "right_knee"))
        shoulders_ok = _kp_ok("left_shoulder") or _kp_ok("right_shoulder")
        upper_body_only = bool(self.model_loaded and has_real_pose and shoulders_ok and not hips_or_knees_ok)

        # Compute body orientation angles and phone gesture
        shoulder_center, hip_center, torso_angle, head_tilt = self._analyze_posture(keypoints, x1, y1, x2, y2)
        phone_gesture_type = self.classify_phone_gesture(keypoints, h) if has_real_pose else None
        is_phone_gesture = phone_gesture_type is not None

        # Avoid flagging upright close-up / seated upper-body framing as horizontal due to wide bbox
        if upper_body_only:
            is_horizontal = torso_angle > 55.0
        else:
            is_horizontal = torso_angle > 55.0 or aspect_ratio > 1.4

        return {
            "keypoints": keypoints,
            "torso_angle_deg": float(round(torso_angle, 1)),
            "head_tilt_deg": float(round(head_tilt, 1)),
            "is_horizontal": bool(is_horizontal),
            "is_phone_gesture": bool(is_phone_gesture),
            "phone_gesture_type": phone_gesture_type,
            "has_real_pose": bool(has_real_pose),
            "upper_body_only": bool(upper_body_only),
            "real_kp_count": int(real_kp_count),
            "shoulder_center": [float(round(v, 1)) for v in shoulder_center],
            "hip_center": [float(round(v, 1)) for v in hip_center],
            "height_px": float(round(h, 1)),
            "width_px": float(round(w, 1)),
            "aspect_ratio": float(round(aspect_ratio, 2)),
        }

    def _detect_phone_gesture(self, keypoints: Dict[str, Any], h: float) -> bool:
        """True if the pose matches a phone-call or texting gesture (see classify_phone_gesture)."""
        return self.classify_phone_gesture(keypoints, h) is not None

    def classify_phone_gesture(self, keypoints: Dict[str, Any], h: float) -> Optional[str]:
        """
        Classify phone-related hand poses.

        Returns:
            "call": a wrist held at ear level (not above the head, which is hardhat adjustment),
                    with the elbow below the wrist.
            "text": both wrists close together in front of the torso (between shoulders and hips).
                    This pose is also typical of two-handed manual work, so downstream logic
                    treats it only as supporting evidence.
            None otherwise.
        """
        if not keypoints:
            return None

        def kp(name: str, min_conf: float = 0.25) -> Optional[Dict[str, Any]]:
            v = keypoints.get(name)
            return v if isinstance(v, dict) and v.get("conf", 0.0) > min_conf else None

        lw, rw = kp("left_wrist"), kp("right_wrist")
        le = kp("left_ear") or kp("left_eye") or kp("nose")
        re = kp("right_ear") or kp("right_eye") or kp("nose")
        le_elbow, re_elbow = kp("left_elbow", 0.20), kp("right_elbow", 0.20)

        call_dist = max(20.0, h * 0.20)
        for wrist, ear, elbow in ((lw, le, le_elbow), (rw, re, re_elbow)):
            if wrist and ear:
                d = math.hypot(wrist["x"] - ear["x"], wrist["y"] - ear["y"])
                not_above_head = wrist["y"] >= (ear["y"] - h * 0.08)
                elbow_ok = elbow is None or elbow["y"] >= wrist["y"] - 20
                if d <= call_dist and not_above_head and elbow_ok:
                    return "call"

        if lw and rw:
            wrist_dist = math.hypot(lw["x"] - rw["x"], lw["y"] - rw["y"])
            ls, lh = kp("left_shoulder"), kp("left_hip")
            if wrist_dist <= max(35.0, h * 0.22) and ls and lh and (ls["y"] < lw["y"] < lh["y"] + 20):
                return "text"

        return None

        lw = keypoints.get("left_wrist")
        rw = keypoints.get("right_wrist")
        le = keypoints.get("left_ear") or keypoints.get("left_eye") or keypoints.get("nose")
        re = keypoints.get("right_ear") or keypoints.get("right_eye") or keypoints.get("nose")
        le_elbow = keypoints.get("left_elbow")
        re_elbow = keypoints.get("right_elbow")

        call_dist = max(20.0, h * 0.20)
        if lw and lw.get("conf", 0) > 0.25 and le and le.get("conf", 0) > 0.25:
            d_left = math.sqrt((lw["x"] - le["x"]) ** 2 + (lw["y"] - le["y"]) ** 2)
            not_above_head = lw["y"] >= (le["y"] - h * 0.08)
            elbow_ok = le_elbow is None or le_elbow.get("conf", 0) < 0.20 or (le_elbow["y"] >= lw["y"] - 20)
            if d_left <= call_dist and not_above_head and elbow_ok:
                return True

        if rw and rw.get("conf", 0) > 0.25 and re and re.get("conf", 0) > 0.25:
            d_right = math.sqrt((rw["x"] - re["x"]) ** 2 + (rw["y"] - re["y"]) ** 2)
            not_above_head = rw["y"] >= (re["y"] - h * 0.08)
            elbow_ok = re_elbow is None or re_elbow.get("conf", 0) < 0.20 or (re_elbow["y"] >= rw["y"] - 20)
            if d_right <= call_dist and not_above_head and elbow_ok:
                return True

        if lw and rw and lw.get("conf", 0) > 0.25 and rw.get("conf", 0) > 0.25:
            wrist_dist = math.sqrt((lw["x"] - rw["x"]) ** 2 + (lw["y"] - rw["y"]) ** 2)
            ls = keypoints.get("left_shoulder")
            lh = keypoints.get("left_hip")
            if wrist_dist <= max(35.0, h * 0.22):
                if ls and lh and (ls["y"] < lw["y"] < lh["y"] + 20):
                    return True

        return False

    def _generate_geometric_keypoints(self, x1: float, y1: float, x2: float, y2: float) -> Dict[str, Any]:
        """Geometric skeleton fallback derived from bounding box geometry."""
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) / 2.0

        return {
            "nose": {"x": round(cx, 1), "y": round(y1 + h * 0.12, 1), "conf": 0.8},
            "left_shoulder": {"x": round(cx - w * 0.25, 1), "y": round(y1 + h * 0.25, 1), "conf": 0.8},
            "right_shoulder": {"x": round(cx + w * 0.25, 1), "y": round(y1 + h * 0.25, 1), "conf": 0.8},
            "left_hip": {"x": round(cx - w * 0.20, 1), "y": round(y1 + h * 0.60, 1), "conf": 0.8},
            "right_hip": {"x": round(cx + w * 0.20, 1), "y": round(y1 + h * 0.60, 1), "conf": 0.8},
            "left_knee": {"x": round(cx - w * 0.18, 1), "y": round(y1 + h * 0.80, 1), "conf": 0.7},
            "right_knee": {"x": round(cx + w * 0.18, 1), "y": round(y1 + h * 0.80, 1), "conf": 0.7},
            "left_ankle": {"x": round(cx - w * 0.15, 1), "y": round(y2, 1), "conf": 0.7},
            "right_ankle": {"x": round(cx + w * 0.15, 1), "y": round(y2, 1), "conf": 0.7},
        }

    def _analyze_posture(
        self, keypoints: Dict[str, Any], x1: float, y1: float, x2: float, y2: float
    ) -> Tuple[List[float], List[float], float, float]:
        """Compute torso angle (deg) and head tilt (deg) from valid keypoints."""
        def _valid(name: str) -> Optional[Dict[str, Any]]:
            kp = keypoints.get(name)
            if isinstance(kp, dict) and kp.get("conf", 0.0) >= 0.25:
                return kp
            return None

        ls_v = _valid("left_shoulder")
        rs_v = _valid("right_shoulder")
        lh_v = _valid("left_hip")
        rh_v = _valid("right_hip")
        nose_v = _valid("nose")

        ls = ls_v or {"x": x1 + (x2 - x1) * 0.25, "y": y1 + (y2 - y1) * 0.25}
        rs = rs_v or {"x": x2 - (x2 - x1) * 0.25, "y": y1 + (y2 - y1) * 0.25}
        shoulder_center = [(ls["x"] + rs["x"]) / 2.0, (ls["y"] + rs["y"]) / 2.0]

        if lh_v and rh_v:
            hip_center = [(lh_v["x"] + rh_v["x"]) / 2.0, (lh_v["y"] + rh_v["y"]) / 2.0]
            dx = shoulder_center[0] - hip_center[0]
            dy = shoulder_center[1] - hip_center[1]
            torso_angle_deg = math.degrees(math.atan2(abs(dx), max(1.0, abs(dy))))
        elif ls_v and rs_v:
            # Hips off-screen (close-up/seated): infer torso tilt from shoulder-line slope
            hip_center = [shoulder_center[0], float(y2)]
            s_dx = abs(ls_v["x"] - rs_v["x"])
            s_dy = abs(ls_v["y"] - rs_v["y"])
            torso_angle_deg = math.degrees(math.atan2(s_dy, max(1.0, s_dx)))
        else:
            lh = lh_v or {"x": x1 + (x2 - x1) * 0.20, "y": y1 + (y2 - y1) * 0.60}
            rh = rh_v or {"x": x2 - (x2 - x1) * 0.20, "y": y1 + (y2 - y1) * 0.60}
            hip_center = [(lh["x"] + rh["x"]) / 2.0, (lh["y"] + rh["y"]) / 2.0]
            dx = shoulder_center[0] - hip_center[0]
            dy = shoulder_center[1] - hip_center[1]
            torso_angle_deg = math.degrees(math.atan2(abs(dx), max(1.0, abs(dy))))

        nose = nose_v or {"x": (x1 + x2) / 2.0, "y": y1 + (y2 - y1) * 0.12}
        h_dx = nose["x"] - shoulder_center[0]
        h_dy = nose["y"] - shoulder_center[1]
        head_tilt_deg = math.degrees(math.atan2(abs(h_dx), max(1.0, abs(h_dy))))

        # Also measure eye/ear roll angle for sideways head-tilt sleeping
        for p1_name, p2_name in (("left_ear", "right_ear"), ("left_eye", "right_eye")):
            p1, p2 = _valid(p1_name), _valid(p2_name)
            if p1 and p2:
                roll_deg = math.degrees(math.atan2(abs(p1["y"] - p2["y"]), max(1.0, abs(p1["x"] - p2["x"]))))
                head_tilt_deg = max(head_tilt_deg, roll_deg)
                break

        # Detect forward head-nod (chin dropping close to shoulder line)
        if nose_v and ls_v and rs_v:
            shoulder_w = math.hypot(ls_v["x"] - rs_v["x"], ls_v["y"] - rs_v["y"])
            if shoulder_w > 10.0 and (shoulder_center[1] - nose_v["y"]) < (0.35 * shoulder_w):
                head_tilt_deg = max(head_tilt_deg, 38.0)

        return shoulder_center, hip_center, torso_angle_deg, head_tilt_deg

_pose_estimator_instance: Optional[PoseEstimator] = None

def warm_up_pose_estimator() -> None:
    """Run the pose model once on a person-sized crop so the first live frame is not slow."""
    estimator = get_pose_estimator()
    if not estimator.model_loaded:
        return
    try:
        estimator.model(np.zeros((320, 160, 3), dtype=np.uint8), verbose=False, conf=0.25, **predict_kwargs())
    except Exception as e:
        logger.warning(f"Pose warm-up skipped: {e}")


def get_pose_estimator() -> PoseEstimator:
    global _pose_estimator_instance
    if _pose_estimator_instance is None:
        _pose_estimator_instance = PoseEstimator()
    return _pose_estimator_instance
