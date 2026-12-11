"""
icsi/fire_detector.py — Visual flame hazard detector with temporal flicker verification.

A colour rule alone cannot tell flame from orange/red safety equipment (hardhats, hi-vis
vests, painted machinery, warning lights): on the bundled CCTV test footage a colour-only
rule raised a fire emergency on every frame of clips that contain no fire. Real flames
differ in two physical ways that this detector checks:

1. Bright core:   flames contain near-white, low-saturation pixels surrounded by
                  orange/yellow; painted surfaces are saturated throughout.
2. Flicker:       flame luminance and shape change frame to frame (roughly 1-10 Hz);
                  static objects stay constant. Consecutive frames are aligned with
                  phase correlation before differencing, and flicker must exceed the
                  change of the rest of the frame, so camera pan does not count as flicker.

3. Anchoring:     a flame stays in place while it flickers; hands, helmets and vests
                  move around. A hazard is confirmed only when the same grid cell holds
                  a region passing checks 1-2 in at least CONFIRM_FRAMES of the last
                  CONFIRM_WINDOW frames. State is kept per camera stream
(``stream_id``) because frames from several cameras share one detector instance.
"""
import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("icsi.fire_detector")

_EMPTY = {
    "has_fire": False,
    "confidence": 0.0,
    "bboxes": [],
    "flame_pixels": 0,
    "area_pct": 0.0,
    "hazard_type": None,
    "candidates": 0,
    "status": "NO_FIRE",
}


class _StreamState:
    def __init__(self, history: int):
        self.frames_y: Deque[np.ndarray] = deque(maxlen=history)      # luminance (analysis scale, float32)
        self.masks: Deque[np.ndarray] = deque(maxlen=history)         # colour candidate masks
        # (time, grid cells holding a qualified region) for the frames of the last CONFIRM_WINDOW_S
        self.cell_hits: Deque[Tuple[float, set]] = deque()
        self.shape: Optional[Tuple[int, int]] = None
        self.confirmed: bool = False                                  # latched hazard state
        self.last_t: Optional[float] = None


class FireDetector:
    """Flame detector: colour candidates -> bright core -> temporal flicker -> persistence."""

    ANALYSIS_WIDTH = 320          # frames are analysed at this width for speed
    HISTORY = 6                   # frames of history for flicker measurement
    MIN_HISTORY = 4               # flicker needs at least this many frames
    # Confirmation is measured in seconds, not frames, so it does not depend on how fast frames
    # arrive: one location must qualify on >= CONFIRM_FRAMES frames spread over >= CONFIRM_SPAN_S
    # inside the last CONFIRM_WINDOW_S. A bright warm patch that "flickers" only while something
    # passes in front of it (under a second) is not confirmed; a fire keeps burning.
    CONFIRM_WINDOW_S = 1.5
    CONFIRM_SPAN_S = 1.0
    CONFIRM_FRAMES = 3
    NOMINAL_FRAME_INTERVAL_S = 0.2  # assumed spacing when a caller gives no timestamps (5 fps)
    MIN_FLICKER = 0.035           # mean |dV|/255 inside region between consecutive frames
    FLICKER_OVER_GLOBAL = 2.5     # region flicker must exceed global frame change by this factor
    MIN_CORE_FRACTION = 0.06      # fraction of region pixels that are bright warm-white core
    MIN_REGION_FRACTION = 0.0006  # minimum region area as a fraction of the frame
    GRID = (24, 14)               # spatial-persistence grid (columns, rows)

    def __init__(self, min_flame_pixels: int = 150, min_confidence: float = 0.65):
        # min_flame_pixels is expressed at full resolution for backward compatibility.
        self.min_flame_pixels = min_flame_pixels
        self.min_confidence = min_confidence
        self._streams: Dict[str, _StreamState] = {}
        self._cv2 = None
        self._load_cv2()

    def _load_cv2(self):
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            logger.warning("opencv-python not available. Visual fire detection disabled.")
            self._cv2 = None

    def reset(self, stream_id: Optional[str] = None) -> None:
        if stream_id is None:
            self._streams.clear()
        else:
            self._streams.pop(stream_id, None)

    def _aligned_diff(self, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        """|cur - prev| after compensating global translation (camera pan) with phase correlation."""
        cv2 = self._cv2
        try:
            (dx, dy), response = cv2.phaseCorrelate(prev, cur)
        except cv2.error:
            dx, dy, response = 0.0, 0.0, 0.0
        if response > 0.1 and (abs(dx) > 0.5 or abs(dy) > 0.5):
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            prev = cv2.warpAffine(prev, m, (prev.shape[1], prev.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return np.abs(cur - prev)

    # ── Per-frame candidate extraction ───────────────────────────────────────

    def _colour_mask(self, bgr: np.ndarray, hsv: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        mask1 = cv2.inRange(hsv, np.array([0, 110, 180], np.uint8), np.array([25, 255, 255], np.uint8))
        mask2 = cv2.inRange(hsv, np.array([26, 80, 200], np.uint8), np.array([45, 255, 255], np.uint8))
        hsv_mask = cv2.bitwise_or(mask1, mask2)
        b, g, r = cv2.split(bgr)
        rgb_mask = ((r > g) & (g > b) & (r > 170) & (g > 90)).astype(np.uint8) * 255
        # Near-white flame core pixels are part of the flame region too.
        core = ((hsv[:, :, 2] >= 230) & (hsv[:, :, 1] <= 90)).astype(np.uint8) * 255
        return cv2.bitwise_or(cv2.bitwise_and(hsv_mask, rgb_mask), core & cv2.dilate(hsv_mask, None, iterations=3))

    def detect(
        self,
        image: np.ndarray,
        exclude_bboxes: Optional[List[List[float]]] = None,
        stream_id: str = "default",
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Analyse one frame of a stream for flame hazards.

        Parameters:
            image: BGR frame.
            exclude_bboxes: worker boxes [x1, y1, x2, y2] (full-resolution) to ignore, since
                            hi-vis clothing, hardhats and skin are flame-coloured. Boxes are
                            widened to cover hardhats and hands that stick out of them.
            stream_id: camera / zone identifier; temporal state is kept per stream.
            timestamp: frame time in seconds (stream clock). Without it frames are taken to be
                       NOMINAL_FRAME_INTERVAL_S apart.

        Returns dict with has_fire, confidence, bboxes (full resolution), flame_pixels,
        area_pct, hazard_type ("FLAME" or None), candidates, status
        ("NO_FIRE" | "CANDIDATE" | "CONFIRMED").
        """
        if self._cv2 is None or image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return dict(_EMPTY)
        cv2 = self._cv2

        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        full_h, full_w = bgr.shape[:2]
        scale = min(1.0, self.ANALYSIS_WIDTH / float(full_w))
        small = cv2.resize(bgr, (max(1, int(full_w * scale)), max(1, int(full_h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        h, w = small.shape[:2]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        y_lum = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        mask = self._colour_mask(small, hsv)
        if exclude_bboxes:
            for eb in exclude_bboxes:
                if len(eb) == 4:
                    # Person boxes rarely include the whole hardhat or outstretched hands, both
                    # of which are flame-coloured: widen by 15% per side and 25% above the head.
                    bw, bh = eb[2] - eb[0], eb[3] - eb[1]
                    ex = [eb[0] - 0.15 * bw, eb[1] - 0.25 * bh, eb[2] + 0.15 * bw, eb[3] + 0.05 * bh]
                    x1, y1 = max(0, int(ex[0] * scale)), max(0, int(ex[1] * scale))
                    x2, y2 = min(w, int(ex[2] * scale) + 1), min(h, int(ex[3] * scale) + 1)
                    mask[y1:y2, x1:x2] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)

        st = self._streams.get(stream_id)
        if st is None or st.shape != (h, w):
            st = _StreamState(self.HISTORY)
            st.shape = (h, w)
            self._streams[stream_id] = st
        if timestamp is None:
            now = (st.last_t + self.NOMINAL_FRAME_INTERVAL_S) if st.last_t is not None else 0.0
        else:
            now = float(timestamp)
        if st.last_t is not None and now < st.last_t:
            # Time went backwards (seek / replay): history from elsewhere is not evidence.
            st = _StreamState(self.HISTORY)
            st.shape = (h, w)
            self._streams[stream_id] = st
        st.last_t = now
        st.frames_y.append(y_lum)
        st.masks.append(mask)

        min_area = max(self.MIN_REGION_FRACTION * h * w, self.min_flame_pixels * scale * scale)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = [c for c in contours if cv2.contourArea(c) >= min_area]

        qualified: List[Tuple[List[float], float, float]] = []   # (bbox_full, area_full, flicker)
        if candidates and len(st.frames_y) >= self.MIN_HISTORY:
            frames = list(st.frames_y)
            diffs = [self._aligned_diff(frames[i - 1], frames[i]) for i in range(1, len(frames))]
            background = mask == 0
            global_change = (
                float(np.mean([d[background].mean() for d in diffs])) / 255.0 if background.any() else 0.0
            )
            flicker_floor = max(self.MIN_FLICKER, self.FLICKER_OVER_GLOBAL * global_change)
            # Flame core: very bright and only mildly saturated (white to pale yellow).
            core_mask = (hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 110)
            for cnt in candidates:
                region = np.zeros((h, w), np.uint8)
                cv2.drawContours(region, [cnt], -1, 1, thickness=-1)
                sel = region.astype(bool)
                n = int(sel.sum())
                if n == 0:
                    continue
                core_frac = float(core_mask[sel].sum()) / n
                if core_frac < self.MIN_CORE_FRACTION:
                    continue
                flicker = float(np.mean([d[sel].mean() for d in diffs])) / 255.0
                if flicker < flicker_floor:
                    continue
                x, y, cw, ch = cv2.boundingRect(cnt)
                bbox = [x / scale, y / scale, (x + cw) / scale, (y + ch) / scale]
                qualified.append(([round(b, 1) for b in bbox], n / (scale * scale), flicker, (x, y, cw, ch)))

        gx, gy = self.GRID
        cells = set()
        for q in qualified:
            x, y, cw, ch = q[3]
            for cx in range(int(x * gx / w), int(min(w - 1, x + cw) * gx / w) + 1):
                for cy in range(int(y * gy / h), int(min(h - 1, y + ch) * gy / h) + 1):
                    cells.add((cx, cy))
        st.cell_hits.append((now, cells))
        while st.cell_hits and now - st.cell_hits[0][0] > self.CONFIRM_WINDOW_S:
            st.cell_hits.popleft()
        cell_times: Dict[Tuple[int, int], List[float]] = {}
        for t_hit, frame_cells in st.cell_hits:
            for c in frame_cells:
                cell_times.setdefault(c, []).append(t_hit)
        anchored = max((len(ts) for ts in cell_times.values()), default=0)
        persistent = any(
            len(ts) >= self.CONFIRM_FRAMES and ts[-1] - ts[0] >= self.CONFIRM_SPAN_S - 1e-6
            for ts in cell_times.values()
        )

        # Hysteresis: confirm when one location keeps qualifying for CONFIRM_SPAN_S; clear only
        # once nothing qualified for a whole CONFIRM_WINDOW_S (flames dip below threshold now and then).
        if not st.confirmed and persistent:
            st.confirmed = True
        elif st.confirmed and not any(cells_ for _, cells_ in st.cell_hits):
            st.confirmed = False
        confirmed = st.confirmed

        if not qualified:
            out = dict(_EMPTY)
            out["candidates"] = len(candidates)
            if confirmed:
                out.update({"has_fire": True, "hazard_type": "FLAME", "confidence": self.min_confidence, "status": "CONFIRMED"})
            else:
                out["status"] = "CANDIDATE" if candidates else "NO_FIRE"
            return out

        qualified = [q[:3] for q in qualified]
        flame_pixels = int(sum(q[1] for q in qualified))
        area_pct = round(flame_pixels / max(1, full_h * full_w) * 100.0, 3)
        mean_flicker = float(np.mean([q[2] for q in qualified]))
        confidence = 0.0
        if confirmed:
            persistence = anchored / max(1, len(st.cell_hits))
            confidence = min(0.98, max(self.min_confidence, 0.55 + 0.25 * persistence + min(0.15, mean_flicker) + min(0.05, area_pct * 0.01)))
        return {
            "has_fire": confirmed,
            "confidence": round(confidence, 2),
            "bboxes": [q[0] for q in qualified],
            "flame_pixels": flame_pixels,
            "area_pct": area_pct,
            "hazard_type": "FLAME" if confirmed else None,
            "candidates": len(candidates),
            "status": "CONFIRMED" if confirmed else "CANDIDATE",
        }


_fire_detector_instance: Optional[FireDetector] = None


def get_fire_detector() -> FireDetector:
    global _fire_detector_instance
    if _fire_detector_instance is None:
        _fire_detector_instance = FireDetector()
    return _fire_detector_instance
