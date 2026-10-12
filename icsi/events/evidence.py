"""
icsi/events/evidence.py — OpenCV-based evidence clip and keyframe exporter.

Each safety event can have an associated:
  - Evidence CLIP: ±window_s seconds around the event (default ±5 s)
  - Keyframe     : a single JPEG frame at event start_t with bounding boxes drawn

Codec priority (Windows-safe)
------------------------------
1. mp4v + .mp4   (works when FFMPEG is available)
2. XVID + .avi   (fallback; always works with OpenCV on Windows)

Face blur is OFF by default (feature_flags.json phase2_investigation.face_blur_on_export).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("icsi.events.evidence")

# Default window around the event
DEFAULT_WINDOW_S = 5.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_cv2():
    """Lazy import cv2 — avoids hard import failure if not installed."""
    try:
        import cv2
        return cv2
    except ImportError:
        logger.error("opencv-python not installed; evidence export unavailable.")
        return None


def _draw_bboxes(
    frame,
    bboxes: List[List[float]],
    labels: Optional[List[str]] = None,
    color: Tuple[int, int, int] = (0, 0, 255),
) -> None:
    """
    Draw bounding boxes on a frame in-place.

    Parameters
    ----------
    frame  : numpy BGR image
    bboxes : list of [x1, y1, x2, y2]
    labels : optional labels per bbox
    color  : BGR color for the rectangles
    """
    cv2 = _open_cv2()
    if cv2 is None or frame is None:
        return
    for i, bbox in enumerate(bboxes):
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = labels[i] if labels and i < len(labels) else ""
        if label:
            cv2.putText(
                frame, label,
                (x1, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
            )


def _try_writer(cv2, out_path: str, fourcc_code: str, fps: float, size: Tuple[int, int]):
    """Try to create a VideoWriter; return None if the codec fails."""
    fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
    writer = cv2.VideoWriter(out_path, fourcc, fps, size)
    if writer and writer.isOpened():
        return writer, out_path
    writer.release() if writer else None
    return None, None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_keyframe(
    video_path: str,
    event_start_t: float,
    bboxes: Optional[List[List[float]]] = None,
    labels: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    event_id: str = "unknown",
) -> Optional[str]:
    """
    Extract a single JPEG keyframe at event_start_t with bounding boxes drawn.

    Parameters
    ----------
    video_path    : path to the source video file.
    event_start_t : timestamp in seconds for the keyframe.
    bboxes        : list of [x1,y1,x2,y2] to annotate on the frame.
    labels        : corresponding label strings (optional).
    output_dir    : directory to save the JPEG (default: data/evidence/<event_id>/).
    event_id      : used to name the output file.

    Returns
    -------
    Absolute path to the saved JPEG, or None on failure.
    """
    cv2 = _open_cv2()
    if cv2 is None:
        return None

    if not os.path.isfile(video_path):
        logger.warning("export_keyframe: video not found: %s", video_path)
        return None

    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data", "evidence", event_id,
        )
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, event_start_t * 1000)
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("export_keyframe: could not read frame at t=%.2f", event_start_t)
            return None

        if bboxes:
            _draw_bboxes(frame, bboxes, labels, color=(0, 0, 255))

        out_path = os.path.join(output_dir, f"keyframe_{event_id}.jpg")
        success = cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if success:
            logger.info("Keyframe saved: %s", out_path)
            return out_path
        logger.warning("export_keyframe: imwrite failed for %s", out_path)
        return None
    finally:
        cap.release()


def export_clip(
    video_path: str,
    event_start_t: float,
    event_end_t: Optional[float] = None,
    window_s: float = DEFAULT_WINDOW_S,
    output_dir: Optional[str] = None,
    event_id: str = "unknown",
) -> Optional[str]:
    """
    Export a video clip covering [event_start_t - window_s, event_end_t + window_s].

    Parameters
    ----------
    video_path    : path to the source video file.
    event_start_t : event start timestamp in seconds.
    event_end_t   : event end timestamp (defaults to event_start_t if None).
    window_s      : seconds of context before/after the event.
    output_dir    : directory to save the clip.
    event_id      : used to name the output file.

    Returns
    -------
    Absolute path to the saved video clip, or None on failure.
    """
    cv2 = _open_cv2()
    if cv2 is None:
        return None

    if not os.path.isfile(video_path):
        logger.warning("export_clip: video not found: %s", video_path)
        return None

    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data", "evidence", event_id,
        )
    os.makedirs(output_dir, exist_ok=True)

    clip_start = max(0.0, event_start_t - window_s)
    clip_end = (event_end_t if event_end_t is not None else event_start_t) + window_s

    cap = cv2.VideoCapture(video_path)
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w == 0 or src_h == 0:
            logger.warning("export_clip: could not determine video dimensions.")
            return None

        size = (src_w, src_h)

        # Try mp4v first, fall back to XVID+avi
        out_path_mp4 = os.path.join(output_dir, f"clip_{event_id}.mp4")
        out_path_avi = os.path.join(output_dir, f"clip_{event_id}.avi")

        writer, out_path = _try_writer(cv2, out_path_mp4, "mp4v", src_fps, size)
        if writer is None:
            writer, out_path = _try_writer(cv2, out_path_avi, "XVID", src_fps, size)
        if writer is None:
            logger.error("export_clip: no working codec found.")
            return None

        # Seek to clip start
        cap.set(cv2.CAP_PROP_POS_MSEC, clip_start * 1000)
        written = 0
        max_frames = int((clip_end - clip_start) * src_fps) + 5  # safety limit

        for _ in range(max_frames):
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms / 1000.0 > clip_end:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            writer.write(frame)
            written += 1

        writer.release()

        if written == 0:
            logger.warning("export_clip: 0 frames written; removing empty file.")
            if os.path.exists(out_path):
                os.remove(out_path)
            return None

        logger.info("Clip saved: %s (%d frames)", out_path, written)
        return out_path

    finally:
        cap.release()
