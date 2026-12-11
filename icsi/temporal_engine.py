"""
icsi/temporal_engine.py — Temporal Behavior & Motion Engine for ICSI Platform.

Maintains multi-frame sliding history per tracked worker ID (e.g. W-001)
and applies temporal multi-signal reasoning for:
- Fall / Collapse detection
- Lying / Collapse detection
- Prolonged Immobility detection
- Possible Sleeping / Drowsiness detection
- Abnormal / Unsafe Posture detection
"""
import logging
import math
import time
from typing import Any, Dict, List, Optional

from icsi.config import settings

logger = logging.getLogger("icsi.temporal_engine")


class WorkerFrameSnapshot:
    """Single frame state snapshot for a tracked worker."""
    def __init__(self, timestamp: float, bbox: List[float], pose_data: Dict[str, Any], zone: str = "Live Camera"):
        self.timestamp = timestamp
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.x1, self.y1, self.x2, self.y2 = bbox
        self.w = max(1.0, self.x2 - self.x1)
        self.h = max(1.0, self.y2 - self.y1)
        self.cx = (self.x1 + self.x2) / 2.0
        self.cy = (self.y1 + self.y2) / 2.0
        self.feet_y = self.y2
        self.aspect_ratio = self.w / self.h
        # Frame size (when known): a box cut off by the frame edge does not show the body's
        # real height or shape.
        fh, fw = pose_data.get("frame_h"), pose_data.get("frame_w")
        margin = 0.03
        self.cut_bottom = bool(fh) and self.y2 >= fh * (1.0 - margin)
        self.cut_any = self.cut_bottom or (bool(fh) and self.y1 <= fh * margin) or (
            bool(fw) and (self.x1 <= fw * margin or self.x2 >= fw * (1.0 - margin)))

        # Pose features
        self.torso_angle = pose_data.get("torso_angle_deg", 0.0)
        self.head_tilt = pose_data.get("head_tilt_deg", 0.0)
        self.is_horizontal = pose_data.get("is_horizontal", False)
        self.has_real_pose = bool(pose_data.get("has_real_pose", False))
        self.upper_body_only = bool(pose_data.get("upper_body_only", False))
        self.is_phone_gesture = pose_data.get("is_phone_gesture", False)
        # "call" (wrist at ear) | "text" (hands together in front) | None. Callers that only
        # set is_phone_gesture are treated as reporting a call gesture.
        self.phone_gesture_type = pose_data.get("phone_gesture_type") or ("call" if self.is_phone_gesture else None)
        self.has_cell_phone = pose_data.get("has_cell_phone", False)
        self.keypoints = pose_data.get("keypoints", {}) or {}
        self.zone = zone
        # Camera-compensated image motion inside the worker box (0..1), see
        # icsi.incident_engine.MotionEnergyEstimator. None when unavailable.
        me = pose_data.get("motion_energy")
        self.motion_energy: Optional[float] = float(me) if me is not None else None

        # Head height above the shoulder line, in shoulder widths. Independent of viewing
        # angle (unlike head_tilt, which reads any profile view as a tilted head):
        # upright ~ +0.3..+1.4, head dropped onto chest / resting on arms <= ~+0.1.
        self.nose_above_shoulders: Optional[float] = None
        nose = self._kp("nose", 0.30)
        ls, rs = self._kp("left_shoulder", 0.30), self._kp("right_shoulder", 0.30)
        if nose and ls and rs:
            sw = math.hypot(ls["x"] - rs["x"], ls["y"] - rs["y"])
            if sw >= 0.08 * self.h:
                self.nose_above_shoulders = ((ls["y"] + rs["y"]) / 2.0 - nose["y"]) / sw

        # Head roll (in-image rotation of the eye or ear line), degrees. Unlike head_tilt this
        # does not grow when the face is seen in profile; a lolled head reads ~20-45 deg.
        self.head_roll: Optional[float] = None
        for a_name, b_name in (("left_eye", "right_eye"), ("left_ear", "right_ear")):
            a, b = self._kp(a_name, 0.50), self._kp(b_name, 0.50)
            if a and b and abs(a["x"] - b["x"]) >= 0.02 * self.h:
                self.head_roll = math.degrees(math.atan2(abs(a["y"] - b["y"]), abs(a["x"] - b["x"])))
                break

        # Leg geometry: hip height above the ankle and ankle reach in front of the hip, both
        # in leg lengths (hip-knee + knee-ankle), using the better-seen side. Sitting or
        # lying on the floor puts the hip level with the ankle and the foot well forward;
        # standing, chair sitting (hip ~0.5 leg above ankle) and squatting do not.
        self.hip_over_ankle: Optional[float] = None
        self.ankle_reach: Optional[float] = None
        best = None
        for side in ("left", "right"):
            hip, knee, ankle = (self._kp(f"{side}_{p}", 0.40) for p in ("hip", "knee", "ankle"))
            if hip and knee and ankle:
                score = hip["conf"] + knee["conf"] + ankle["conf"]
                if best is None or score > best[0]:
                    best = (score, hip, knee, ankle)
        if best:
            _, hip, knee, ankle = best
            leg = (math.hypot(hip["x"] - knee["x"], hip["y"] - knee["y"])
                   + math.hypot(knee["x"] - ankle["x"], knee["y"] - ankle["y"]))
            if leg >= 0.15 * max(self.h, self.w):
                self.hip_over_ankle = (ankle["y"] - hip["y"]) / leg
                self.ankle_reach = abs(ankle["x"] - hip["x"]) / leg

        # Limb positions for motion measurement, in units of box height:
        #   body_kp: relative to the shoulder centre (preferred). Cancels camera pan/zoom and
        #            box truncation at the frame edge: a sleeping head does not move relative
        #            to its own shoulders even while the camera reframes.
        #   rel_kp:  relative to the box origin (fallback when shoulders are not visible).
        self.rel_kp: Dict[str, tuple] = {}
        self.body_kp: Dict[str, tuple] = {}
        shoulder_c = ((ls["x"] + rs["x"]) / 2.0, (ls["y"] + rs["y"]) / 2.0) if (ls and rs) else None
        for name in ("nose", "left_wrist", "right_wrist"):
            kp = self._kp(name, 0.35)
            if kp:
                self.rel_kp[name] = ((kp["x"] - self.x1) / self.h, (kp["y"] - self.y1) / self.h)
                if shoulder_c:
                    self.body_kp[name] = ((kp["x"] - shoulder_c[0]) / self.h, (kp["y"] - shoulder_c[1]) / self.h)

    def _kp(self, name: str, min_conf: float) -> Optional[Dict[str, Any]]:
        kp = self.keypoints.get(name) if isinstance(self.keypoints, dict) else None
        if isinstance(kp, dict) and kp.get("conf", 0.0) >= min_conf:
            return kp
        return None


class TemporalWorkerState:
    """Sliding history and temporal state machine for a single worker (e.g. W-001)."""

    # Largest gap between consecutive samples that still counts as continuous observation.
    MAX_SAMPLE_GAP_S = 1.0

    def __init__(self, worker_id: str):
        self.worker_id = worker_id
        self.history: List[WorkerFrameSnapshot] = []
        self.max_history_seconds: float = 45.0
        self.last_event_time: float = 0.0
        self.current_event: Optional[Dict[str, Any]] = None
        self.has_fallen: bool = False
        self.fall_time: Optional[float] = None
        # Rapid descent seen, waiting for the body to settle flat (see _evaluate_fall).
        self._fall_pending: Optional[Dict[str, Any]] = None
        # Time of the last reported fall: a new fall must start from an upright pose seen after it.
        self._last_fall_t: float = float("-inf")
        # Last seconds of the track this one took over mid-movement (see TemporalEngine._adopt_lineage).
        # Read only by the fall rule: a fall can split one person into two track IDs.
        self.lineage: List[WorkerFrameSnapshot] = []
        self._lineage_parent: Optional["TemporalWorkerState"] = None

    def _fall_samples(self) -> List[WorkerFrameSnapshot]:
        return self.lineage + self.history if self.lineage else self.history

    def _fall_reported_until(self) -> float:
        """Last fall time of this track, or of the track it continues (one fall, one report)."""
        parent = self._lineage_parent
        return max(self._last_fall_t, parent._last_fall_t) if parent is not None else self._last_fall_t

    def add_snapshot(self, snapshot: WorkerFrameSnapshot):
        """Append frame snapshot and prune old history."""
        self.history.append(snapshot)
        cutoff = snapshot.timestamp - self.max_history_seconds
        self.history = [s for s in self.history if s.timestamp >= cutoff]

    def analyze_behavior(self, current: WorkerFrameSnapshot) -> List[Dict[str, Any]]:
        """
        Evaluate multi-signal temporal behavior rules over sliding history window.
        Returns list of detected behavior events.
        """
        if len(self.history) < 2:
            return []

        events = []

        # ── 1. FALL / COLLAPSE DETECTION ─────────────────────────────────────
        fall_event = self._evaluate_fall(current)
        if fall_event:
            self.has_fallen = True
            self.fall_time = current.timestamp
            events.append(fall_event)
        elif self.has_fallen and current.torso_angle < 35.0 and current.aspect_ratio < 0.95:
            self.has_fallen = False
            self.fall_time = None

        # ── 2. LYING / COLLAPSE DETECTION ────────────────────────────────────
        lying_event = self._evaluate_lying(current)
        if lying_event and not fall_event:
            events.append(lying_event)

        # ── 2b. WORKER DOWN (seated / lying on the floor, fall not observed) ──
        down_event = None
        if not fall_event and not lying_event and not self.has_fallen:
            down_event = self._evaluate_worker_down(current)
            if down_event:
                events.append(down_event)

        # ── 3. PROLONGED IMMOBILITY DETECTION ─────────────────────────────────
        immobility_event = self._evaluate_immobility(current, is_post_fall=self.has_fallen)
        if immobility_event and not fall_event:
            events.append(immobility_event)

        # ── 4. POSSIBLE SLEEPING / DROWSINESS ─────────────────────────────────
        sleeping_event = self._evaluate_sleeping(current)
        if sleeping_event and not fall_event and not lying_event:
            events.append(sleeping_event)

        # ── 5. ABNORMAL / UNSAFE POSTURE ──────────────────────────────────────
        posture_event = self._evaluate_posture(current)
        # A worker on the floor or asleep is already reported; "bending" would be a misread.
        if posture_event and not (fall_event or lying_event or down_event or sleeping_event):
            events.append(posture_event)

        # ── 6. CELL PHONE USAGE ──────────────────────────────────────────────
        phone_event = self._evaluate_cell_phone(current)
        if phone_event and not fall_event:
            events.append(phone_event)

        return events

    def _window(self, current: WorkerFrameSnapshot, seconds: float):
        """
        Samples within the last `seconds`, and whether history actually spans that window.
        Rules named "prolonged"/"sustained" must only fire once the window is covered;
        otherwise two frames 0.4 s apart would satisfy a 10 s immobility rule.
        """
        start = current.timestamp - seconds
        samples = [s for s in self.history if s.timestamp >= start]
        if not samples:
            return samples, False
        # Covered when the window start is reached by the samples themselves, or by continuous
        # history: the last sample before the start is close enough to the first one inside.
        # Spacing frames d apart, the samples inside a window only span floor(seconds/d)*d,
        # which at e.g. 3 fps (d=0.32 s) is 2.24 s of a 2.5 s window and never reached 90%.
        covered = samples[0].timestamp - start <= seconds * 0.1
        if not covered:
            before = [s for s in self.history if s.timestamp < start]
            covered = bool(before) and samples[0].timestamp - before[-1].timestamp <= self.MAX_SAMPLE_GAP_S
        return samples, covered

    @staticmethod
    def _median(values: List[float]) -> float:
        v = sorted(values)
        return v[len(v) // 2] if v else 0.0

    def _limb_span(self, samples: List[WorkerFrameSnapshot], name: str) -> Optional[float]:
        """
        Robust displacement range of a keypoint over the samples, in box heights (None if
        rarely visible). Uses shoulder-anchored positions when available for most samples,
        else box-relative ones; the 10th-90th percentile range ignores single-frame pose glitches.
        """
        need = max(2, len(samples) // 2)
        pts = [s.body_kp[name] for s in samples if name in s.body_kp]
        if len(pts) < need:
            pts = [s.rel_kp[name] for s in samples if name in s.rel_kp]
            if len(pts) < need:
                return None

        def p_range(vals: List[float]) -> float:
            v = sorted(vals)
            lo, hi = v[int(0.1 * (len(v) - 1))], v[int(round(0.9 * (len(v) - 1)))]
            return hi - lo

        return math.hypot(p_range([p[0] for p in pts]), p_range([p[1] for p in pts]))

    def _centroid_drift(self, samples: List[WorkerFrameSnapshot]) -> float:
        """Max centroid displacement over the samples, in median box heights."""
        drift = math.hypot(max(s.cx for s in samples) - min(s.cx for s in samples),
                           max(s.cy for s in samples) - min(s.cy for s in samples))
        return drift / max(1.0, self._median([s.h for s in samples]))

    @staticmethod
    def _is_flat_lying(s: WorkerFrameSnapshot) -> bool:
        """
        Body lying flat (judged from pose). A seated worker slumped
        forward (e.g. over a desk or steering wheel) has a 40-65 deg torso and must not
        count as lying. Upper-body-only framing (hips off-screen) can never be judged lying.
        """
        if s.upper_body_only:
            return False
        if s.has_real_pose:
            return s.torso_angle >= 65.0
        return s.torso_angle >= 65.0 or s.aspect_ratio > 1.6

    # ── Fall rule ─────────────────────────────────────────────────────────────────────
    # A fall is a fast descent of the body followed by the body lying flat. Both are read
    # from the person box, which a detector finds reliably even when the person is upside
    # down, foreshortened or half out of the frame; the pose model is not (on real fall
    # footage it reports a lying person's torso as anywhere from 0 to 80 degrees), so pose
    # is only reported as supporting evidence. Thresholds were measured on the UR Fall
    # Detection dataset (front camera, 10 falls and 10 daily activities such as bending,
    # sitting and picking things up) and the bundled site clips, at 6 and 10 fps.
    FALL_DESCENT_SECONDS = 1.05   # the top of the box must fall within this time ...
    FALL_MIN_DROP = 0.40          # ... by this share of the body height it had before
    FALL_UPRIGHT_MAX_AR = 1.0     # "before" must be an upright box (width/height)
    FALL_MAX_BOTTOM_RISE = 0.15   # body heights the box bottom may rise (else: leaving the frame top)
    FALL_SETTLE_SECONDS = 2.5     # time allowed after the descent for the body to settle flat
    FALL_RECOVER_SHARE = 0.25     # back up above this share of the drop: it was not a fall
    FALL_FLAT_MIN_AR = 1.0        # settled box must be at least this flat ...
    FALL_FLAT_GAIN = 1.4          # ... and this much flatter than the upright box
    FALL_CONFIRM_GAP_SECONDS = 1.0  # two consecutive flat samples, at most this far apart

    FALL_MAX_SAMPLE_GAP_SECONDS = 0.5  # descent must be tracked without a longer gap
    FALL_CLOSEUP_MIN_AR = 0.75  # box cut by the frame bottom and this wide: an upper-body close-up

    def _tracked_through(self, start: WorkerFrameSnapshot, end: WorkerFrameSnapshot) -> bool:
        """
        Same person from start to end. Across a detection gap longer than
        FALL_MAX_SAMPLE_GAP_SECONDS the tracker may have moved the ID onto someone else,
        so the box after the gap must stay centred over the box before it.
        """
        span = [s for s in self._fall_samples() if start.timestamp <= s.timestamp <= end.timestamp]
        for a, b in zip(span, span[1:]):
            if b.timestamp - a.timestamp > self.FALL_MAX_SAMPLE_GAP_SECONDS and not (a.x1 <= b.cx <= a.x2):
                return False
        return True

    def _find_rapid_descent(self, current: WorkerFrameSnapshot) -> Optional[WorkerFrameSnapshot]:
        """The upright sample the body fell from, if the box top dropped fast enough to it."""
        for s in self._fall_samples():
            if s is current or s.timestamp <= self._fall_reported_until():
                continue
            if not (0.0 < current.timestamp - s.timestamp <= self.FALL_DESCENT_SECONDS):
                continue
            if s.aspect_ratio >= self.FALL_UPRIGHT_MAX_AR:
                continue
            if s.upper_body_only or (s.cut_bottom and s.aspect_ratio >= self.FALL_CLOSEUP_MIN_AR):
                continue  # close-up: only the upper body is in view, its box height is not body height
            if not self._tracked_through(s, current):
                continue
            dropped = current.y1 - s.y1 >= self.FALL_MIN_DROP * s.h
            grounded = current.y2 >= s.y2 - self.FALL_MAX_BOTTOM_RISE * s.h
            if dropped and grounded:
                return s
        return None

    def _evaluate_fall(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """
        Two-stage fall detection:
        1. Rapid descent: within FALL_DESCENT_SECONDS the top of the person box falls by at
           least FALL_MIN_DROP of the upright body height, and the bottom does not rise.
        2. Settled flat: within FALL_SETTLE_SECONDS after that, two consecutive samples show
           a box at least FALL_FLAT_MIN_AR wide-for-its-height and FALL_FLAT_GAIN times
           flatter than when upright, with the person still down.
        Bending, crouching and sitting down drop the box top more slowly and never turn it
        flat; a person leaving through the top of the frame raises the box bottom.
        """
        pend = self._fall_pending
        if pend is None:
            ref = self._find_rapid_descent(current)
            if ref is None:
                return None
            pend = self._fall_pending = {"t": current.timestamp, "ref": ref}

        ref: WorkerFrameSnapshot = pend["ref"]
        expired = current.timestamp - pend["t"] > self.FALL_SETTLE_SECONDS
        recovered = current.y1 < ref.y1 + self.FALL_RECOVER_SHARE * ref.h
        if expired or recovered:
            self._fall_pending = None
            # The body may already be dropping again from a new upright position.
            if not expired:
                return None
            ref2 = self._find_rapid_descent(current)
            if ref2 is not None:
                self._fall_pending = {"t": current.timestamp, "ref": ref2}
            return None

        need = max(self.FALL_FLAT_MIN_AR, self.FALL_FLAT_GAIN * ref.aspect_ratio)
        samples = self._fall_samples()
        prev = samples[-2] if len(samples) >= 2 and samples[-1] is current else None
        settled = (
            current.aspect_ratio >= need
            and prev is not None
            and prev.aspect_ratio >= need
            and current.timestamp - prev.timestamp <= self.FALL_CONFIRM_GAP_SECONDS
        )
        if not settled:
            return None

        self._fall_pending = None
        if ref.timestamp <= self._fall_reported_until():
            return None  # the track this one continues already reported this fall
        self._last_fall_t = current.timestamp
        drop = (current.y1 - ref.y1) / max(ref.h, 1.0)
        descent_s = max(0.0, pend["t"] - ref.timestamp)
        flat_gain = current.aspect_ratio / max(ref.aspect_ratio, 1e-3)
        confidence = min(0.97, 0.80 + 0.15 * min(1.0, (drop - self.FALL_MIN_DROP) / 0.4) + 0.02 * min(2.0, flat_gain - self.FALL_FLAT_GAIN))
        notes = [
            f"Body top dropped {round(drop * 100)}% of standing height in {round(descent_s, 2)} s",
            f"Body box went from upright ({round(ref.aspect_ratio, 2)} w/h) to flat ({round(current.aspect_ratio, 2)} w/h)",
        ]
        if current.has_real_pose and not current.upper_body_only:
            notes.append(f"Pose torso angle: {round(ref.torso_angle, 1)}° -> {round(current.torso_angle, 1)}°")
        return {
            "type": "FALL",
            "severity": "EMERGENCY",
            "severity_level": 3,
            "confidence": round(confidence, 2),
            "title": "Possible Fall-Related Emergency",
            "description": f"Worker {self.worker_id} dropped rapidly and is lying flat.",
            "evidence_notes": notes,
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }

    # A person who drops fast and then vanishes through the bottom edge of the view has fallen
    # out of the camera's sight (typical for a desk webcam or a low camera): there is no
    # settled flat box to confirm, so leaving the view is the confirmation.
    FALL_LOST_CONFIRM_SECONDS = 0.6   # unseen this long after the descent
    FALL_EDGE_MARGIN = 0.03           # last box bottom within this share of the frame bottom

    def evaluate_fall_out_of_view(self, now: float, frame_height: float) -> Optional[Dict[str, Any]]:
        """Called on frames where this worker was NOT detected."""
        pend = self._fall_pending
        if pend is None or not self.history or frame_height <= 0:
            return None
        if now - pend["t"] > self.FALL_SETTLE_SECONDS:
            self._fall_pending = None
            return None
        last = self.history[-1]
        if now - last.timestamp < self.FALL_LOST_CONFIRM_SECONDS:
            return None
        if last.y2 < frame_height * (1.0 - self.FALL_EDGE_MARGIN):
            return None  # vanished elsewhere (occlusion, walked off): not evidence of a fall
        ref: WorkerFrameSnapshot = pend["ref"]
        self._fall_pending = None
        self._last_fall_t = last.timestamp
        self.has_fallen = True
        self.fall_time = last.timestamp
        drop = (last.y1 - ref.y1) / max(ref.h, 1.0)
        return {
            "type": "FALL",
            "severity": "EMERGENCY",
            "severity_level": 3,
            "confidence": 0.82,
            "title": "Possible Fall-Related Emergency",
            "description": f"Worker {self.worker_id} dropped rapidly and fell out of the camera view.",
            "evidence_notes": [
                f"Body top dropped {round(drop * 100)}% of standing height in {round(max(0.0, pend['t'] - ref.timestamp), 2)} s",
                f"Then left the bottom edge of the view and was not seen for {round(now - last.timestamp, 1)} s",
            ],
            "timestamp": now,
            "worker_id": self.worker_id,
            "zone": last.zone,
            "bbox": last.bbox,
        }

    LYING_SECONDS = 3.0

    def _evaluate_lying(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate sustained flat lying (>= LYING_SECONDS) without a observed fall transition."""
        samples, covered = self._window(current, self.LYING_SECONDS)
        if not covered or len(samples) < 3 or not self._is_flat_lying(current):
            return None
        flat = [s for s in samples if self._is_flat_lying(s)]
        if len(flat) < 0.7 * len(samples):
            return None
        duration = current.timestamp - flat[0].timestamp
        return {
            "type": "PROLONGED_LYING",
            "severity": "SAFETY_ALERT",
            "severity_level": 2,
            "confidence": 0.88,
            "title": "Prolonged Lying / Safety Alert",
            "description": f"Worker {self.worker_id} observed lying on ground for >{round(duration, 1)}s. Worker may require assistance.",
            "evidence_notes": [
                f"Flat body posture in {len(flat)}/{len(samples)} frames over {round(duration, 1)}s",
                f"Current torso angle: {round(current.torso_angle, 1)}°",
            ],
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }

    WORKER_DOWN_SECONDS = 2.5
    DOWN_MAX_HIP_OVER_ANKLE = 0.35   # leg lengths; chair sitting is ~0.5, standing ~1.0
    DOWN_MIN_ANKLE_REACH = 0.60      # leg lengths; squatting keeps the feet under the body

    @classmethod
    def _is_on_ground(cls, s: WorkerFrameSnapshot) -> Optional[bool]:
        if s.hip_over_ankle is None or s.ankle_reach is None:
            return None
        return s.hip_over_ankle <= cls.DOWN_MAX_HIP_OVER_ANKLE and s.ankle_reach >= cls.DOWN_MIN_ANKLE_REACH

    def _evaluate_worker_down(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Worker sitting or lying on the floor with legs out, sustained for WORKER_DOWN_SECONDS.

        Covers people who are already down when first seen (no fall transition to observe),
        e.g. after being struck or after a fall outside the camera view.
        """
        samples, covered = self._window(current, self.WORKER_DOWN_SECONDS)
        if not covered or self._is_on_ground(current) is not True:
            return None
        measured = [v for v in (self._is_on_ground(s) for s in samples) if v is not None]
        if len(measured) < 3 or len(measured) < 0.5 * len(samples):
            return None
        down = sum(measured)
        if down < 0.7 * len(measured):
            return None
        return {
            "type": "WORKER_DOWN",
            "severity": "SAFETY_ALERT",
            "severity_level": 2,
            "confidence": round(min(0.92, 0.70 + 0.2 * down / len(measured)), 2),
            "title": "Worker Down on Floor",
            "description": f"Worker {self.worker_id} is sitting or lying on the floor. Check whether they are injured.",
            "evidence_notes": [
                f"On-floor leg posture in {down}/{len(measured)} measured frames",
                f"Hip height above ankle: {round(current.hip_over_ankle or 0.0, 2)} leg lengths",
            ],
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }

    # Whole-body stillness thresholds, in box heights (scale-invariant across camera distances).
    IMMOBILE_MAX_CENTROID_DRIFT = 0.08
    IMMOBILE_MAX_LIMB_SPAN = 0.10
    IMMOBILE_MAX_MOTION = 0.022
    IMMOBILE_MIN_DOWN_SHARE = 0.7  # share of the window the worker must be down (floor / lying)

    def _is_down(self, s: WorkerFrameSnapshot) -> bool:
        """On the floor or lying: pose says so, or the body box is flat (wider than tall)."""
        if self._is_flat_lying(s) or self._is_on_ground(s):
            return True
        # From the box alone only when the whole body is in view (not cut off by an edge).
        return not s.upper_body_only and not s.cut_any and s.aspect_ratio >= self.FALL_FLAT_MIN_AR

    def _evaluate_immobility(self, current: WorkerFrameSnapshot, is_post_fall: bool) -> Optional[Dict[str, Any]]:
        """Whole body (position and visible limbs) still for settings.IMMOBILITY_SECONDS."""
        window = settings.IMMOBILITY_SECONDS
        samples, covered = self._window(current, window)
        if not covered or len(samples) < 4:
            return None

        # Standing or sitting upright and still (watching a machine, reading, at a desk) is
        # normal. "Unresponsive" means still while down: after a fall, on the floor or lying.
        if not is_post_fall:
            down = sum(1 for s in samples if self._is_down(s))
            if down < self.IMMOBILE_MIN_DOWN_SHARE * len(samples):
                return None

        drift = self._centroid_drift(samples)
        if drift >= self.IMMOBILE_MAX_CENTROID_DRIFT:
            return None
        image_still = self._image_still(samples, self.IMMOBILE_MAX_MOTION)
        if image_still is False:
            return None  # body in place but visibly moving (hands, head): working, not immobile
        if image_still is None:
            limb_spans = {n: self._limb_span(samples, n) for n in ("nose", "left_wrist", "right_wrist")}
            if any(v is not None and v >= self.IMMOBILE_MAX_LIMB_SPAN for v in limb_spans.values()):
                return None

        severity = "EMERGENCY" if is_post_fall else "SAFETY_ALERT"
        level = 3 if is_post_fall else 2
        title = "Possible Fall / Unresponsive Worker" if is_post_fall else "Prolonged Immobility"
        return {
            "type": "PROLONGED_IMMOBILITY",
            "severity": severity,
            "severity_level": level,
            "confidence": 0.90 if is_post_fall else 0.82,
            "title": title,
            "description": f"Worker {self.worker_id} has remained immobile for >{int(window)}s.",
            "evidence_notes": [
                f"Position drift: {round(drift * 100, 1)}% of body height over {int(window)}s",
                f"Post-fall status: {is_post_fall}",
            ],
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }

    SLEEP_HEAD_LOW_MAX = 0.15     # nose_above_shoulders at or below this = head dropped
    SLEEP_HEAD_ROLL_MIN = 22.0    # or head rolled to the side by at least this (degrees)
    SLEEP_MAX_NOSE_SPAN = 0.12     # head nearly still (box heights)
    SLEEP_MAX_WRIST_SPAN = 0.12    # hands not working (box heights)
    SLEEP_MAX_MOTION = 0.026       # median image motion in the worker box (see MotionEnergyEstimator)

    def _image_still(self, samples: List[WorkerFrameSnapshot], max_motion: float) -> Optional[bool]:
        """Whether median image motion in the worker box is below max_motion (None if unmeasured)."""
        vals = [s.motion_energy for s in samples if s.motion_energy is not None]
        if len(vals) < max(3, len(samples) // 2):
            return None
        return self._median(vals) <= max_motion

    def _evaluate_sleeping(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """
        Possible sleeping / drowsiness: head dropped to shoulder level or below, with head
        and hands still, sustained for settings.SLEEPING_CONFIRMATION_SECONDS.
        Head position is measured relative to the shoulders and motion relative to the
        body box, so side views and moving cameras do not produce false alerts.
        """
        window = settings.SLEEPING_CONFIRMATION_SECONDS
        samples, covered = self._window(current, window)
        if not covered or len(samples) < 4:
            return None

        def drowsy_head(s: WorkerFrameSnapshot) -> Optional[bool]:
            if s.nose_above_shoulders is None and s.head_roll is None:
                return None
            dropped = s.nose_above_shoulders is not None and s.nose_above_shoulders <= self.SLEEP_HEAD_LOW_MAX
            rolled = s.head_roll is not None and s.head_roll >= self.SLEEP_HEAD_ROLL_MIN
            return dropped or rolled

        # Head down over a phone is phone use (its own rule), not sleep.
        phone_frames = sum(1 for s in samples if s.has_cell_phone)
        if phone_frames >= max(self.PHONE_MIN_OBJECT_FRAMES, math.ceil(self.PHONE_MIN_OBJECT_SHARE * len(samples))):
            return None

        measured = [v for v in (drowsy_head(s) for s in samples) if v is not None]
        if len(measured) < 0.5 * len(samples):
            return None  # head not visible often enough to judge
        low = sum(1 for v in measured if v)
        if low < 0.7 * len(measured):
            return None

        # Stillness: image motion in the worker box is the primary measure (robust to noisy
        # keypoints in slumped poses); keypoint spans are the fallback when it is unavailable.
        nose_span = self._limb_span(samples, "nose")
        image_still = self._image_still(samples, self.SLEEP_MAX_MOTION)
        if image_still is False:
            return None  # worker visibly moving
        if image_still is None:
            if nose_span is not None and nose_span > self.SLEEP_MAX_NOSE_SPAN:
                return None
            for wrist_name in ("left_wrist", "right_wrist"):
                span = self._limb_span(samples, wrist_name)
                if span is not None and span > self.SLEEP_MAX_WRIST_SPAN:
                    return None  # active hand movement indicates work, not sleep

        return {
            "type": "POSSIBLE_SLEEPING",
            "severity": "SAFETY_ALERT",
            "severity_level": 2,
            "confidence": round(min(0.92, 0.70 + 0.25 * (low / len(measured) - 0.7) / 0.3), 2),
            "title": "Possible Sleeping / Drowsiness",
            "description": f"Worker {self.worker_id} exhibits sustained head drop with no head or hand movement.",
            "evidence_notes": [
                f"Head dropped or rolled in {low}/{len(measured)} measured frames over {int(window)}s",
                f"Median image motion: {round(100 * self._median([s.motion_energy for s in samples if s.motion_energy is not None] or [0.0]), 2)}%"
                if image_still is not None else f"Head movement: {round((nose_span or 0.0) * 100, 1)}% of body height",
            ],
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }

    def _evaluate_posture(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """Evaluate abnormal posture (e.g. awkward bending or dangerous body inclination)."""
        window = settings.POSTURE_CONFIRMATION_SECONDS
        samples, covered = self._window(current, window)
        if not covered or len(samples) < 3:
            return None

        bending_count = sum(1 for s in samples if 30.0 <= s.torso_angle <= 65.0 and s.aspect_ratio < 1.35)
        if bending_count >= len(samples) * 0.60:
            return {
                "type": "ABNORMAL_POSTURE",
                "severity": "SAFETY_ALERT",
                "severity_level": 2,
                "confidence": 0.78,
                "title": "Abnormal / Unsafe Posture",
                "description": f"Worker {self.worker_id} exhibits sustained awkward bending posture in operational zone.",
                "evidence_notes": [
                    f"Bending torso tilt angle: {round(current.torso_angle, 1)}°",
                ],
                "timestamp": current.timestamp,
                "worker_id": self.worker_id,
                "zone": current.zone,
                "bbox": current.bbox,
            }
        return None

    PHONE_WINDOW_SECONDS = 3.0
    PHONE_MIN_OBJECT_FRAMES = 2
    # Share of the window's frames that must contain the phone, so the rule means the same at
    # any frame rate (2 frames is 13% of a 3 s window at 5 fps but only 7% at 10 fps, where a
    # one-off misdetection on a black glove was enough).
    PHONE_MIN_OBJECT_SHARE = 0.2

    def _evaluate_cell_phone(self, current: WorkerFrameSnapshot) -> Optional[Dict[str, Any]]:
        """
        Cell phone use: a phone object detected with the worker in >= 20% (and >= 2) of the
        frames of the last 3 s.

        Pose gestures (hand at ear, hands together in front) only raise confidence. On their
        own they are not reliable: on real footage they match head-on-arms sleeping, hands
        working at face height and rescuers attending to a fallen worker.
        """
        recent, _ = self._window(current, self.PHONE_WINDOW_SECONDS)
        if not recent:
            return None

        obj_count = sum(1 for s in recent if s.has_cell_phone)
        if obj_count < max(self.PHONE_MIN_OBJECT_FRAMES, math.ceil(self.PHONE_MIN_OBJECT_SHARE * len(recent))):
            return None
        call_count = sum(1 for s in recent if s.phone_gesture_type == "call")
        gesture_count = sum(1 for s in recent if s.phone_gesture_type)

        conf = 0.95 if call_count else (0.92 if gesture_count else 0.85)
        return {
            "type": "CELL_PHONE_USE",
            "severity": "SAFETY_ALERT",
            "severity_level": 2,
            "confidence": conf,
            "title": "Cell Phone Usage / Distracted Worker",
            "description": f"Worker {self.worker_id} observed using a cell phone in active operational zone.",
            "evidence_notes": [
                f"Phone object detected in {obj_count}/{len(recent)} frames; phone gesture in {gesture_count}/{len(recent)} frames",
            ],
            "timestamp": current.timestamp,
            "worker_id": self.worker_id,
            "zone": current.zone,
            "bbox": current.bbox,
        }


class TemporalEngine:
    """Central manager for worker temporal state tracking."""

    # Drop per-worker state for tracks not seen for this long (track IDs are never reused
    # by the tracker, so stale states would otherwise accumulate for the life of the server).
    STALE_WORKER_SECONDS = 120.0

    def __init__(self):
        self.worker_states: Dict[str, TemporalWorkerState] = {}
        self._last_seen: Dict[str, float] = {}

    def process_worker_frame(
        self, worker_id: str, bbox: List[float], pose_data: Dict[str, Any], timestamp: Optional[float] = None, zone: str = "Live Camera"
    ) -> List[Dict[str, Any]]:
        """Process a frame for a tracked worker and return detected behavioral events."""
        if timestamp is None:
            timestamp = time.time()

        snapshot = WorkerFrameSnapshot(timestamp, bbox, pose_data, zone)
        if worker_id not in self.worker_states:
            state = TemporalWorkerState(worker_id)
            self._adopt_lineage(state, snapshot)
            self.worker_states[worker_id] = state
        self._last_seen[worker_id] = timestamp
        self._prune_stale(timestamp)

        state = self.worker_states[worker_id]
        state.add_snapshot(snapshot)

        return state.analyze_behavior(snapshot)

    # A new track continues an existing one when it starts within this time of that track's
    # last sample, centred over its last box and overlapping it vertically.
    LINEAGE_MAX_GAP_SECONDS = 0.6

    def _adopt_lineage(self, state: TemporalWorkerState, first: WorkerFrameSnapshot) -> None:
        """
        A falling body changes shape so fast that the tracker can lose it and start a new ID
        (or the detector briefly splits it into two boxes). Hand the new track the recent
        samples, pending descent and last-fall time of the track it continues, so the fall
        rule still sees the upright start. The centring test is the one _tracked_through uses
        across gaps, so an ID jumping to a person beside the old one is not adopted.
        """
        keep = TemporalWorkerState.FALL_DESCENT_SECONDS + TemporalWorkerState.FALL_SETTLE_SECONDS
        best, best_dist = None, float("inf")
        for parent in self.worker_states.values():
            if not parent.history:
                continue
            last = parent.history[-1]
            if not (0.0 <= first.timestamp - last.timestamp <= self.LINEAGE_MAX_GAP_SECONDS):
                continue
            if not (last.x1 <= first.cx <= last.x2 and first.y1 < last.y2 and first.y2 > last.y1):
                continue
            dist = abs(first.cx - last.cx)
            if dist < best_dist:
                best, best_dist = parent, dist
        if best is None:
            return
        state.lineage = [s for s in best._fall_samples() if s.timestamp >= first.timestamp - keep]
        state._fall_pending = dict(best._fall_pending) if best._fall_pending else None
        state._last_fall_t = best._last_fall_t
        state._lineage_parent = best

    def check_unseen(self, now: float, seen_ids, frame_height: float) -> List[Dict[str, Any]]:
        """Fall evidence for workers not detected in this frame (see evaluate_fall_out_of_view)."""
        events = []
        for wid, state in self.worker_states.items():
            if wid in seen_ids:
                continue
            ev = state.evaluate_fall_out_of_view(now, frame_height)
            if ev:
                events.append(ev)
        return events

    def _prune_stale(self, now: float) -> None:
        stale = [wid for wid, t in self._last_seen.items() if now - t > self.STALE_WORKER_SECONDS or t - now > self.STALE_WORKER_SECONDS]
        for wid in stale:
            self._last_seen.pop(wid, None)
            self.worker_states.pop(wid, None)

    def reset(self):
        """Reset state."""
        self.worker_states.clear()
        self._last_seen.clear()


_temporal_engine_instance: Optional[TemporalEngine] = None

def get_temporal_engine() -> TemporalEngine:
    global _temporal_engine_instance
    if _temporal_engine_instance is None:
        _temporal_engine_instance = TemporalEngine()
    return _temporal_engine_instance
