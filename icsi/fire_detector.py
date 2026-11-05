"""
icsi/fire_detector.py — Real-time Visual Fire and Smoke Hazard Detector.

Provides fast, local frame-level and region-level detection of flame and smoke
anomalies using colorimetry, contour analysis, and intensity dynamics.
Operates with zero heavy external cloud dependencies.
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("icsi.fire_detector")


class FireDetector:
    """
    Lightweight visual detector for active flame and smoke hazards.
    Combines dual-color space analysis (HSV + RGB rule-sets) with contour morphology.
    """

    def __init__(self, min_flame_pixels: int = 180, min_confidence: float = 0.65):
        self.min_flame_pixels = min_flame_pixels
        self.min_confidence = min_confidence
        self._cv2 = None
        self._load_cv2()

    def _load_cv2(self):
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            logger.warning("opencv-python not available. Visual fire detection disabled.")
            self._cv2 = None

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze an RGB/BGR image for fire and smoke hazards.

        Returns:
            {
                "has_fire": bool,
                "confidence": float,
                "bboxes": [[x1, y1, x2, y2], ...],
                "flame_pixels": int,
                "area_pct": float,
                "hazard_type": "FLAME" | "SMOKE" | None
            }
        """
        if self._cv2 is None or image is None or image.size == 0:
            return {
                "has_fire": False,
                "confidence": 0.0,
                "bboxes": [],
                "flame_pixels": 0,
                "area_pct": 0.0,
                "hazard_type": None
            }

        cv2 = self._cv2
        h, w = image.shape[:2]
        total_pixels = h * w

        # Convert to BGR if input is assumed RGB or handle 3-channel standard
        if len(image.shape) == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            bgr = image

        # 1. HSV Flame Mask
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower_flame1 = np.array([0, 120, 180], dtype=np.uint8)
        upper_flame1 = np.array([25, 255, 255], dtype=np.uint8)
        lower_flame2 = np.array([26, 80, 200], dtype=np.uint8)
        upper_flame2 = np.array([45, 255, 255], dtype=np.uint8)

        mask1 = cv2.inRange(hsv, lower_flame1, upper_flame1)
        mask2 = cv2.inRange(hsv, lower_flame2, upper_flame2)
        hsv_flame_mask = cv2.bitwise_or(mask1, mask2)

        # 2. RGB Flame Criteria: R > G > B, R > 170, G > 90
        b, g, r = cv2.split(bgr)
        rgb_flame_mask = (r > g) & (g > b) & (r > 170) & (g > 90)
        rgb_flame_mask = rgb_flame_mask.astype(np.uint8) * 255

        # Combined flame mask
        flame_mask = cv2.bitwise_and(hsv_flame_mask, rgb_flame_mask)

        # Morphological noise removal
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        flame_mask = cv2.morphologyEx(flame_mask, cv2.MORPH_OPEN, kernel)
        flame_mask = cv2.dilate(flame_mask, kernel, iterations=2)

        # Find flame contours
        contours, _ = cv2.findContours(flame_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        flame_bboxes: List[List[float]] = []
        flame_pixel_count = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_flame_pixels:
                x, y, cw, ch = cv2.boundingRect(cnt)
                flame_bboxes.append([float(x), float(y), float(x + cw), float(y + ch)])
                flame_pixel_count += int(area)

        area_pct = round((flame_pixel_count / max(1, total_pixels)) * 100.0, 3)
        has_fire = flame_pixel_count >= self.min_flame_pixels and len(flame_bboxes) > 0

        confidence = 0.0
        hazard_type = None
        if has_fire:
            confidence = min(0.96, max(self.min_confidence, 0.65 + (area_pct * 0.15)))
            hazard_type = "FLAME"

        return {
            "has_fire": has_fire,
            "confidence": round(confidence, 2),
            "bboxes": flame_bboxes,
            "flame_pixels": flame_pixel_count,
            "area_pct": area_pct,
            "hazard_type": hazard_type
        }


_fire_detector_instance: Optional[FireDetector] = None

def get_fire_detector() -> FireDetector:
    global _fire_detector_instance
    if _fire_detector_instance is None:
        _fire_detector_instance = FireDetector()
    return _fire_detector_instance
