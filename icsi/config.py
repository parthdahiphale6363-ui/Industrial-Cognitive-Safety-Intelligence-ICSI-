"""
icsi/config.py — Centralized Configuration Engine for ICSI Platform.

Reads environment variables and fallback settings for:
- Detection & Pose models (YOLOv8 / YOLO26 / Pose)
- Detection & NMS thresholds
- Temporal behavior confirmation windows
- Event severity & Alert cooldown
- Notification & VLM feature flags
"""
import os
import json
from typing import Any, Dict, Optional
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

class Settings:
    # ── Model Configuration ──────────────────────────────────────────────────
    MODEL_PATH: str = os.getenv("MODEL_PATH", "yolov8n.pt")
    MODEL_TYPE: str = os.getenv("MODEL_TYPE", "yolov8")  # "yolov8" | "yolo26"
    POSE_MODEL_PATH: str = os.getenv("POSE_MODEL_PATH", "yolov8n-pose.pt")
    POSE_MODEL_TYPE: str = os.getenv("POSE_MODEL_TYPE", "ultralytics_pose") # "ultralytics_pose" | "mediapipe"
    TRACKER_TYPE: str = os.getenv("TRACKER_TYPE", "bytetrack")

    # ── Detection & Confidence Thresholds ────────────────────────────────────
    MIN_DETECTION_CONFIDENCE: float = float(os.getenv("MIN_DETECTION_CONFIDENCE", "0.35"))
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
    IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    PERSON_CONFIDENCE_THRESHOLD: float = float(os.getenv("PERSON_CONFIDENCE_THRESHOLD", "0.35"))

    # ── Temporal Behavior Confirmation Windows (in seconds) ───────────────────
    FALL_CONFIRMATION_SECONDS: float = float(os.getenv("FALL_CONFIRMATION_SECONDS", "1.5"))
    IMMOBILITY_SECONDS: float = float(os.getenv("IMMOBILITY_SECONDS", "10.0"))
    SLEEPING_CONFIRMATION_SECONDS: float = float(os.getenv("SLEEPING_CONFIRMATION_SECONDS", "8.0"))
    POSTURE_CONFIRMATION_SECONDS: float = float(os.getenv("POSTURE_CONFIRMATION_SECONDS", "3.0"))

    # ── Alerting & Deduplication ─────────────────────────────────────────────
    ALERT_COOLDOWN: float = float(os.getenv("ALERT_COOLDOWN", "15.0"))
    REPEATED_EVENT_WINDOW: float = float(os.getenv("REPEATED_EVENT_WINDOW", "30.0"))

    # ── Feature Flags & Options ───────────────────────────────────────────────
    ENABLE_VLM: bool = os.getenv("ENABLE_VLM", "true").lower() in ("true", "1", "yes")
    ENABLE_NOTIFICATIONS: bool = os.getenv("ENABLE_NOTIFICATIONS", "true").lower() in ("true", "1", "yes")
    ENABLE_CLAHE: bool = os.getenv("ENABLE_CLAHE", "true").lower() in ("true", "1", "yes")
    CLAHE_CLIP: float = float(os.getenv("CLAHE_CLIP", "2.0"))

    # ── Evidence Storage ──────────────────────────────────────────────────────
    EVIDENCE_PRE_SECONDS: float = float(os.getenv("EVIDENCE_PRE_SECONDS", "5.0"))
    EVIDENCE_POST_SECONDS: float = float(os.getenv("EVIDENCE_POST_SECONDS", "5.0"))

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        return {
            "MODEL_PATH": cls.MODEL_PATH,
            "MODEL_TYPE": cls.MODEL_TYPE,
            "POSE_MODEL_PATH": cls.POSE_MODEL_PATH,
            "POSE_MODEL_TYPE": cls.POSE_MODEL_TYPE,
            "TRACKER_TYPE": cls.TRACKER_TYPE,
            "MIN_DETECTION_CONFIDENCE": cls.MIN_DETECTION_CONFIDENCE,
            "CONFIDENCE_THRESHOLD": cls.CONFIDENCE_THRESHOLD,
            "IOU_THRESHOLD": cls.IOU_THRESHOLD,
            "PERSON_CONFIDENCE_THRESHOLD": cls.PERSON_CONFIDENCE_THRESHOLD,
            "FALL_CONFIRMATION_SECONDS": cls.FALL_CONFIRMATION_SECONDS,
            "IMMOBILITY_SECONDS": cls.IMMOBILITY_SECONDS,
            "SLEEPING_CONFIRMATION_SECONDS": cls.SLEEPING_CONFIRMATION_SECONDS,
            "POSTURE_CONFIRMATION_SECONDS": cls.POSTURE_CONFIRMATION_SECONDS,
            "ALERT_COOLDOWN": cls.ALERT_COOLDOWN,
            "REPEATED_EVENT_WINDOW": cls.REPEATED_EVENT_WINDOW,
            "ENABLE_VLM": cls.ENABLE_VLM,
            "ENABLE_NOTIFICATIONS": cls.ENABLE_NOTIFICATIONS,
            "EVIDENCE_PRE_SECONDS": cls.EVIDENCE_PRE_SECONDS,
            "EVIDENCE_POST_SECONDS": cls.EVIDENCE_POST_SECONDS,
        }

settings = Settings()
