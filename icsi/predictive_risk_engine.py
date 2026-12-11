"""
icsi/predictive_risk_engine.py — Predictive Risk Score Engine for ICSI Platform.

Computes a 0–100 composite risk score per tracked worker by fusing:
  - Pose angle (torso tilt, head drop)
  - Motion velocity (sudden fast movement or prolonged stillness)
  - PPE compliance status
  - Fall / collapse signals from the incident engine
  - Anomaly burst detection (zone-level violation rate spikes)

The score is designed to be threshold-free: it continuously reflects the
worker's danger level without requiring hard if/else rules, so the UI can
show smooth, live-updating risk gauges.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("icsi.predictive_risk_engine")

# ─── Scoring weights (sum to 1.0) ────────────────────────────────────────────
_W_PPE        = 0.30   # Missing PPE → core compliance weight
_W_POSE       = 0.25   # Torso / head angle → posture danger
_W_FALL       = 0.25   # Active fall / emergency signal
_W_VELOCITY   = 0.10   # Sudden acceleration or prolonged stillness
_W_BURST      = 0.10   # Zone anomaly burst penalty

# ─── Anomaly Burst Detector config ───────────────────────────────────────────
_BURST_WINDOW_SEC    = 60      # rolling window for violation rate
_BURST_THRESHOLD_X   = 2.5    # violation rate must exceed baseline × this
_BURST_MIN_EVENTS    = 4      # minimum events to declare a burst
_BURST_COOLDOWN_SEC  = 120    # suppress re-fire within this window
_BURST_BASELINE_FLOOR = 1.0 / 60.0   # baseline never drops below 1 event/min
_BURST_BASELINE_ALPHA_PER_SEC = 0.01  # EMA rate (~100 s time constant)


class PredictiveRiskEngine:
    """
    Stateful per-worker risk scorer.

    Usage::

        engine = PredictiveRiskEngine()
        score_result = engine.score_worker(worker_dict)
        burst_info   = engine.check_zone_burst(zone)
    """

    def __init__(self) -> None:
        # velocity history: {worker_id: deque of (timestamp, cx, cy)}
        self._position_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=30))
        # burst: {zone: deque of event timestamps}
        self._zone_event_log: Dict[str, deque] = defaultdict(lambda: deque())
        # baseline violation rate per zone: {zone: float violations/sec}
        self._zone_baseline: Dict[str, float] = defaultdict(float)
        self._zone_baseline_ts: Dict[str, float] = {}
        # cooldown: {zone: last_burst_ts}
        self._zone_burst_cooldown: Dict[str, float] = defaultdict(float)

    # ─── Public API ──────────────────────────────────────────────────────────

    def score_worker(self, worker: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute a 0–100 risk score for a single tracked worker dict.

        Expected keys in `worker`:
          - id / track_id: str
          - bbox: [x1, y1, x2, y2]
          - compliant: bool
          - missing_ppe: List[str]
          - pose: {torso_angle_deg, head_tilt_deg, is_horizontal, is_phone_gesture}
          - emergency_type: Optional[str]  (FALL / COLLAPSE / IMMOBILITY)
          - safety_alert_type: Optional[str]
          - zone: str

        Returns the input dict enriched with:
          - risk_score: int  (0–100)
          - risk_level: str  (SAFE / LOW / MEDIUM / HIGH / CRITICAL)
          - risk_breakdown: dict  (component scores)
        """
        worker_id = str(worker.get("id") or worker.get("track_id") or "unknown")
        bbox = worker.get("bbox", [0, 0, 100, 200])
        now = time.time()

        # ── 1. PPE component ────────────────────────────────────────────────
        ppe_score = self._ppe_score(worker)

        # ── 2. Pose component ───────────────────────────────────────────────
        pose_score = self._pose_score(worker)

        # ── 3. Fall / emergency component ───────────────────────────────────
        fall_score = self._fall_score(worker)

        # ── 4. Velocity component ────────────────────────────────────────────
        velocity_score = self._velocity_score(worker_id, bbox, now)

        # ── 5. Burst component (zone-level) ──────────────────────────────────
        burst_score = self._burst_score(worker.get("zone", "unknown"))

        # ── Composite ────────────────────────────────────────────────────────
        raw = (
            _W_PPE      * ppe_score      +
            _W_POSE     * pose_score     +
            _W_FALL     * fall_score     +
            _W_VELOCITY * velocity_score +
            _W_BURST    * burst_score
        )
        risk_score = int(min(100, max(0, round(raw))))
        risk_level = self._score_to_level(risk_score)

        result = dict(worker)
        result["risk_score"]     = risk_score
        result["risk_level"]     = risk_level
        result["risk_breakdown"] = {
            "ppe":      round(ppe_score, 1),
            "pose":     round(pose_score, 1),
            "fall":     round(fall_score, 1),
            "velocity": round(velocity_score, 1),
            "burst":    round(burst_score, 1),
        }
        return result

    def record_zone_event(self, zone: str, timestamp: Optional[float] = None) -> None:
        """Record a violation/alert event for a zone (for burst detection)."""
        ts = timestamp if timestamp is not None else time.time()
        self._zone_event_log[zone].append(ts)

    def _zone_rate(self, zone: str, now: float) -> Tuple[int, float]:
        """Prune the rolling window and return (event_count, rate_per_sec)."""
        log = self._zone_event_log[zone]
        cutoff = now - _BURST_WINDOW_SEC
        while log and log[0] < cutoff:
            log.popleft()
        return len(log), len(log) / _BURST_WINDOW_SEC

    def _tick_baseline(self, zone: str, rate_per_sec: float, now: float) -> float:
        """
        Advance the zone baseline EMA based on elapsed wall-clock time.

        The update depends only on time elapsed since the last update, so the
        baseline evolves identically no matter how many callers read it per frame.
        """
        last = self._zone_baseline_ts.get(zone)
        if last is None:
            self._zone_baseline[zone] = _BURST_BASELINE_FLOOR
            self._zone_baseline_ts[zone] = now
            return _BURST_BASELINE_FLOOR
        dt = now - last
        if dt >= 1.0:
            alpha = 1.0 - (1.0 - _BURST_BASELINE_ALPHA_PER_SEC) ** dt
            prev = self._zone_baseline[zone]
            self._zone_baseline[zone] = max(_BURST_BASELINE_FLOOR, prev + alpha * (rate_per_sec - prev))
            self._zone_baseline_ts[zone] = now
        return self._zone_baseline[zone]

    def check_zone_burst(self, zone: str, consume_alert: bool = False) -> Dict[str, Any]:
        """
        Returns burst detection result for a zone.

        ``is_burst`` reflects the current rate versus baseline. ``should_alert``
        is True only when a burst is active and the zone is outside its alert
        cooldown. The cooldown is consumed only when ``consume_alert=True``
        (the frame pipeline that actually broadcasts), so read-only callers
        such as risk scoring or ``GET /api/burst-status`` never suppress alerts.

        Returns::
            {
                "is_burst": bool,
                "should_alert": bool,
                "rate_per_min": float,
                "baseline_per_min": float,
                "multiplier": float,
                "event_count": int,
            }
        """
        now = time.time()
        event_count, rate_per_sec = self._zone_rate(zone, now)
        baseline = self._tick_baseline(zone, rate_per_sec, now)
        multiplier = rate_per_sec / baseline if baseline > 1e-9 else 0.0

        is_burst = event_count >= _BURST_MIN_EVENTS and multiplier >= _BURST_THRESHOLD_X
        should_alert = is_burst and (now - self._zone_burst_cooldown[zone]) > _BURST_COOLDOWN_SEC
        if should_alert and consume_alert:
            self._zone_burst_cooldown[zone] = now

        return {
            "is_burst":        is_burst,
            "should_alert":    should_alert,
            "rate_per_min":    round(rate_per_sec * 60.0, 2),
            "baseline_per_min": round(baseline * 60.0, 2),
            "multiplier":      round(multiplier, 2),
            "event_count":     event_count,
        }

    def get_zone_burst_score(self, zone: str) -> float:
        """Return 0–100 burst penalty for a zone (read-only; never consumes alert cooldown)."""
        info = self.check_zone_burst(zone)
        multiplier = info["multiplier"]
        if not info["is_burst"]:
            # Pre-burst penalty: only apply if multiplier is above 1
            return min(100.0, max(0.0, (multiplier - 1.0) * 20.0))
        return min(100.0, 40.0 + (multiplier - _BURST_THRESHOLD_X) * 15.0)

    # ─── Internal scoring helpers ─────────────────────────────────────────────

    def _ppe_score(self, worker: Dict[str, Any]) -> float:
        """0–100 based on number and type of missing PPE items."""
        if worker.get("compliant", True):
            return 0.0
        missing = worker.get("missing_ppe", [])
        # hardhat/helmet is highest risk
        high_risk = {"hardhat", "helmet", "hard hat"}
        med_risk   = {"vest", "hi-vis", "safety vest"}
        score = 0.0
        for item in missing:
            item_l = item.lower()
            if any(k in item_l for k in high_risk):
                score += 45.0
            elif any(k in item_l for k in med_risk):
                score += 30.0
            else:
                score += 20.0
        return min(100.0, score)

    def _pose_score(self, worker: Dict[str, Any]) -> float:
        """0–100 based on torso angle, head tilt, and horizontal flag."""
        pose = worker.get("pose", {})
        if not pose:
            return 0.0

        torso   = float(pose.get("torso_angle_deg", 0))
        head    = float(pose.get("head_tilt_deg", 0))
        is_horiz = bool(pose.get("is_horizontal", False))

        # Torso: 0°=upright (safe), 90°=lying (danger)
        torso_score = min(100.0, torso * (100.0 / 90.0))

        # Head: tilt > 30° is concerning
        head_score = min(100.0, max(0.0, (head - 30.0) * (100.0 / 60.0)))

        if is_horiz:
            return min(100.0, max(torso_score, 75.0))

        return min(100.0, torso_score * 0.7 + head_score * 0.3)

    def _fall_score(self, worker: Dict[str, Any]) -> float:
        """0–100 based on active emergency / alert type."""
        etype = (worker.get("emergency_type") or "").upper()
        atype = (worker.get("safety_alert_type") or "").upper()

        if etype in ("FALL", "COLLAPSE"):
            return 100.0
        if etype == "IMMOBILITY":
            return 80.0
        if atype in ("FALL_RISK", "POSTURE_ALERT"):
            return 60.0
        if atype in ("CELL_PHONE_USE", "SLEEPING"):
            return 30.0

        # If there's any emergency_type, give moderate score
        if etype:
            return 50.0
        return 0.0

    def _velocity_score(self, worker_id: str, bbox: List[float], now: float) -> float:
        """
        0–100 based on motion anomaly:
          - Sudden high acceleration → risk of fall
          - Complete stillness for >30s → immobility risk
        """
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        history = self._position_history[worker_id]
        history.append((now, cx, cy))

        if len(history) < 3:
            return 0.0

        # Compute velocity over last 2 frames
        (t1, x1, y1), (t2, x2, y2) = history[-3], history[-1]
        dt = max(0.001, t2 - t1)
        speed = math.sqrt((x2 - x1)**2 + (y2 - y1)**2) / dt  # px/s

        # Compute acceleration (speed change)
        (t0, x0, y0) = history[-2]
        dt0 = max(0.001, t0 - t1)
        speed_prev = math.sqrt((x0 - x1)**2 + (y0 - y1)**2) / dt0
        accel = abs(speed - speed_prev) / dt

        # High acceleration → danger (fast fall)
        accel_score = min(100.0, accel * 0.5)

        # Prolonged stillness
        oldest = history[0]
        elapsed = now - oldest[0]
        if elapsed > 30.0:
            total_movement = sum(
                math.sqrt((history[i][1]-history[i-1][1])**2 + (history[i][2]-history[i-1][2])**2)
                for i in range(1, len(history))
            )
            avg_movement = total_movement / max(1, len(history) - 1)
            if avg_movement < 2.0 and elapsed > 30.0:
                stillness_score = min(80.0, (elapsed - 30.0) * 1.5)
                return max(accel_score, stillness_score)

        return accel_score

    def _burst_score(self, zone: str) -> float:
        """Return 0–100 burst penalty for this zone."""
        return self.get_zone_burst_score(zone)

    @staticmethod
    def _score_to_level(score: int) -> str:
        if score >= 80:
            return "CRITICAL"
        if score >= 60:
            return "HIGH"
        if score >= 40:
            return "MEDIUM"
        if score >= 20:
            return "LOW"
        return "SAFE"


# ─── Singleton ───────────────────────────────────────────────────────────────

_engine_instance: Optional[PredictiveRiskEngine] = None


def get_risk_engine() -> PredictiveRiskEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = PredictiveRiskEngine()
    return _engine_instance
