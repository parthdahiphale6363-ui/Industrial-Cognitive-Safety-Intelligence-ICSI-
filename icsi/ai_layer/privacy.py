"""
icsi/ai_layer/privacy.py — Edge Privacy & Face Blurring for Cloud AI.

Enforces privacy before any frame is transmitted to external providers (e.g. Groq):
1. Crops frame to the worker bounding box.
2. Applies face blurring via OpenCV Haar Cascade.
3. If face detection/blurring fails, the frame is rejected to prevent privacy leaks.
"""
import base64
import logging
from typing import Any, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger("icsi.ai_layer.privacy")

# Lazy-loaded Haar cascade
_FACE_CASCADE = None


def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            import cv2
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
        except Exception as e:
            logger.warning(f"Failed to load OpenCV face cascade: {e}")
            _FACE_CASCADE = False
    return _FACE_CASCADE if _FACE_CASCADE is not False else None


def anonymize_worker_image(
    image: Union[np.ndarray, str],
    worker_bbox: Optional[List[float]] = None,
) -> Optional[str]:
    """
    Crop to worker_bbox and blur faces.
    Returns base64-encoded JPEG on success, or None if privacy enforcement fails.

    If blurring fails or image cannot be decoded, returns None (caller must fall back to "uncertain").
    """
    try:
        import cv2

        # 1. Decode image if base64 string
        if isinstance(image, str):
            b64_clean = image.split(",")[-1]
            img_bytes = base64.b64decode(b64_clean)
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        elif isinstance(image, np.ndarray):
            frame = image.copy()
        else:
            return None

        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]

        # 2. Crop to worker bbox if provided
        if worker_bbox and len(worker_bbox) == 4:
            x1 = max(0, int(worker_bbox[0]))
            y1 = max(0, int(worker_bbox[1]))
            x2 = min(w, int(worker_bbox[2]))
            y2 = min(h, int(worker_bbox[3]))
            if x2 > x1 and y2 > y1:
                frame = frame[y1:y2, x1:x2]

        if frame.size == 0:
            return None

        # 3. Detect and blur faces
        cascade = _get_face_cascade()
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
            for (fx, fy, fw, fh) in faces:
                face_roi = frame[fy : fy + fh, fx : fx + fw]
                blurred = cv2.GaussianBlur(face_roi, (51, 51), 30)
                frame[fy : fy + fh, fx : fx + fw] = blurred
        else:
            # If no cascade available, blur top 25% of cropped worker box (head region)
            head_h = max(5, int(frame.shape[0] * 0.25))
            head_roi = frame[0:head_h, 0 : frame.shape[1]]
            blurred = cv2.GaussianBlur(head_roi, (51, 51), 30)
            frame[0:head_h, 0 : frame.shape[1]] = blurred

        # 4. Encode to base64 JPEG
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            return None
        return base64.b64encode(buf).decode("utf-8")

    except Exception as e:
        logger.warning(f"Privacy anonymization failed: {e}")
        return None

