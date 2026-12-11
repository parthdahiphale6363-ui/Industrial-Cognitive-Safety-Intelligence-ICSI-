"""
icsi/vision_confirm.py — local vision-model second opinion for live cameras.

Pose keypoints show a head that drops or rolls, but not closed eyes: a person asleep sitting
upright (the usual webcam / desk / vehicle case) looks the same to the pose rules as a person
who is awake and still. When a tracked person has been still for a few seconds, a crop of
them is sent to the local vision model (Ollama, e.g. qwen2.5vl) in the background. Two
"asleep, eyes closed" answers at least CONFIRM_SPAN_S apart, with the person still in
between, raise POSSIBLE_SLEEPING through the normal incident pipeline.

Design limits:
- Live streams only (no media_time): recorded video is analysed faster or slower than real
  time, where a background answer would land on the wrong frame.
- Local model only (ICSI_AI_PROVIDER=ollama): live camera frames never leave the machine.
- One request in flight at a time across all cameras, and per person at most one every
  REQUEST_INTERVAL_S, so the GPU stays free for detection.
- ICSI_VISION_CONFIRM=0 turns it off.
"""
from __future__ import annotations

import base64
import logging
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ICSI-VisionConfirm")

SYSTEM_PROMPT = (
    "You check one person in a workplace camera image for sleep. Reply with one JSON object only: "
    '{"state": "ASLEEP" | "AWAKE" | "UNCLEAR", "eyes_closed": true | false | null, '
    '"looking_at_device": true | false, "confidence": 0.0-1.0, "reason": "<= 15 words"}. '
    "ASLEEP only when the eyes are clearly closed (not just looking down) and the person is resting: "
    "head drooping, tilted back, or supported by a hand, arm, desk, wheel or headrest. "
    "Someone looking down at a phone, tablet, book or work in their hands is AWAKE. "
    "If the eyes or face cannot be seen clearly, answer UNCLEAR."
)
USER_TEXT = "Is this person asleep? Answer with the JSON object."


@dataclass
class _WorkerState:
    answers: Deque[Tuple[float, bool, float, str]] = field(default_factory=lambda: deque(maxlen=4))
    last_request: float = float("-inf")
    in_flight: bool = False
    still_since: Optional[float] = None
    pending_event: Optional[Dict[str, Any]] = None


class VisionConfirmer:
    STILL_SECONDS = 3.0          # person still this long before the first check
    STILL_MAX_MOTION = 0.026     # median in-box image motion counted as still (as the sleep rule)
    REQUEST_INTERVAL_S = 4.0     # per person, between checks
    CONFIRM_SPAN_S = 3.0         # two agreeing answers at least this far apart
    MIN_CONFIDENCE = 0.6
    CROP_PAD = 0.15
    CROP_MAX_SIDE = 512
    STALE_S = 60.0

    def __init__(self, ask: Optional[Callable[[str], Dict[str, Any]]] = None, inline: bool = False):
        """ask: the model call (default: local Ollama). inline: answer synchronously (tests)."""
        self._ask = ask or _ask_local_model
        self._inline = inline
        self._lock = threading.Lock()
        self._states: Dict[Tuple[str, str], _WorkerState] = {}
        self._last_seen: Dict[Tuple[str, str], float] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-confirm")
        self._busy = False

    # ── public ────────────────────────────────────────────────────────────────
    @staticmethod
    def available() -> bool:
        if os.getenv("ICSI_VISION_CONFIRM", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        try:
            from icsi.groq_service import _vision_target
            target = _vision_target()
        except Exception:
            return False
        return bool(target) and target.get("kind") == "ollama"

    def observe(
        self,
        stream: str,
        worker_id: str,
        now: float,
        image: Optional[np.ndarray],
        bbox: List[float],
        recent_motion: List[Optional[float]],
        is_down: bool,
    ) -> List[Dict[str, Any]]:
        """Feed one frame for one person; returns a confirmed POSSIBLE_SLEEPING event, if any."""
        key = (stream, worker_id)
        with self._lock:
            st = self._states.setdefault(key, _WorkerState())
            self._last_seen[key] = now
            self._prune(now)

            still = self._is_still(recent_motion) and not is_down
            if not still:
                st.still_since = None
                st.answers.clear()
                st.pending_event = None
                return []
            if st.still_since is None:
                st.still_since = now

            events: List[Dict[str, Any]] = []
            if st.pending_event is not None:
                ev = dict(st.pending_event, timestamp=now, bbox=bbox)
                st.pending_event = None
                events.append(ev)

            ready = (
                now - st.still_since >= self.STILL_SECONDS
                and now - st.last_request >= self.REQUEST_INTERVAL_S
                and not st.in_flight
                and not self._busy
                and image is not None
            )
            if ready:
                crop = self._crop_jpeg_b64(image, bbox)
                if crop is not None:
                    st.in_flight = True
                    st.last_request = now
                    self._busy = True
                    if not self._inline:
                        self._pool.submit(self._check, key, now, crop, worker_id)
            run_now = ready and self._inline and st.in_flight
        if run_now:
            self._check(key, now, crop, worker_id)
        return events

    def reset_stream(self, stream: str) -> None:
        with self._lock:
            for key in [k for k in self._states if k[0] == stream]:
                self._states.pop(key, None)
                self._last_seen.pop(key, None)

    # ── internals ─────────────────────────────────────────────────────────────
    def _is_still(self, motion: List[Optional[float]]) -> bool:
        vals = sorted(v for v in motion if v is not None)
        if len(vals) < 3:
            return False
        return vals[len(vals) // 2] <= self.STILL_MAX_MOTION

    def _crop_jpeg_b64(self, image: np.ndarray, bbox: List[float]) -> Optional[str]:
        import cv2
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw <= 4 or bh <= 4:
            return None
        x1 = int(max(0, x1 - bw * self.CROP_PAD))
        y1 = int(max(0, y1 - bh * self.CROP_PAD))
        x2 = int(min(w, x2 + bw * self.CROP_PAD))
        y2 = int(min(h, y2 + bh * self.CROP_PAD))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        scale = self.CROP_MAX_SIDE / max(crop.shape[:2])
        if scale < 1:
            crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode() if ok else None

    def _check(self, key: Tuple[str, str], asked_at: float, crop_b64: str, worker_id: str) -> None:
        try:
            result = self._ask(crop_b64)
        except Exception as e:  # never let a model error reach the detection loop
            result = {"status": "ERROR", "error": str(e)}
        with self._lock:
            self._busy = False
            st = self._states.get(key)
            if st is None:
                return
            st.in_flight = False
            if st.still_since is None or st.still_since > asked_at:
                return  # person moved since the frame was taken
            data = result.get("data") if result.get("status") == "SUCCESS" else None
            if not isinstance(data, dict):
                logger.debug(f"vision check failed: {result.get('error')}")
                return
            asleep = (
                str(data.get("state", "")).upper() == "ASLEEP"
                and data.get("eyes_closed") is True
                and not data.get("looking_at_device")
            )
            try:
                conf = float(data.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            st.answers.append((asked_at, asleep and conf >= self.MIN_CONFIDENCE, conf, str(data.get("reason", ""))[:120]))
            if len(st.answers) >= 2:
                (t1, a1, c1, _), (t2, a2, c2, reason) = st.answers[-2], st.answers[-1]
                if a1 and a2 and t2 - t1 >= self.CONFIRM_SPAN_S:
                    st.pending_event = {
                        "type": "POSSIBLE_SLEEPING",
                        "severity": "SAFETY_ALERT",
                        "severity_level": 2,
                        "confidence": round(min(0.95, (c1 + c2) / 2), 2),
                        "title": "Possible Sleeping / Drowsiness",
                        "description": f"Worker {worker_id} appears asleep (eyes closed, resting) and has been still.",
                        "evidence_notes": [
                            f"Vision model: eyes closed and resting in 2 checks {round(t2 - t1, 1)} s apart",
                            f"Still for {round(t2 - (st.still_since or t1), 1)} s",
                            f"Model note: {reason}" if reason else "",
                        ],
                        "worker_id": worker_id,
                        "source": "vision_model",
                    }
                    st.pending_event["evidence_notes"] = [n for n in st.pending_event["evidence_notes"] if n]
                    st.answers.clear()

    def _prune(self, now: float) -> None:
        for key in [k for k, t in self._last_seen.items() if now - t > self.STALE_S or t - now > self.STALE_S]:
            self._last_seen.pop(key, None)
            self._states.pop(key, None)


def _ask_local_model(crop_b64: str) -> Dict[str, Any]:
    from icsi.groq_service import _vision_json
    return _vision_json(SYSTEM_PROMPT, USER_TEXT, crop_b64)


_instance: Optional[VisionConfirmer] = None
_instance_lock = threading.Lock()


def get_vision_confirmer() -> VisionConfirmer:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = VisionConfirmer()
        return _instance

