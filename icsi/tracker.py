"""
ByteTrack-style Multi-Object Tracker with Kalman Filter.

Provides persistent worker IDs across video frames using:
- 8-state Kalman filter (x, y, w, h, vx, vy, vw, vh) per track
- IoU-based Hungarian association for detection-to-track matching
- Track lifecycle management (tentative → confirmed → lost → deleted)
- Per-worker compliance state history for temporal smoothing
- Motion interpolation for smooth rendering between detections
"""
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── PPE temporal smoothing (per track) ───────────────────────────────────────
# Each frame the detector emits signed evidence per PPE item (> 0 missing, < 0 worn).
# Tracks keep an exponential moving average and flag an item with hysteresis, so a
# violation needs consistent evidence over ~2 frames and single-frame flicker is ignored.
PPE_EMA_ALPHA = 0.4
PPE_MISSING_ON = 0.30
PPE_MISSING_OFF = 0.10
PPE_NO_EVIDENCE_DECAY = 0.85

logger = logging.getLogger("icsi.tracker")

# Try scipy for Hungarian algorithm; fallback to greedy matching
try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy not installed. Using greedy IoU matching (less optimal).")


class KalmanFilter:
    """
    Simple 8-state Kalman filter for bounding box tracking.
    State: [cx, cy, w, h, vx, vy, vw, vh]
    Measurement: [cx, cy, w, h]
    """

    def __init__(self):
        self.ndim = 4
        dt = 1.0  # time step

        # State transition matrix (constant velocity model)
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = dt

        # Measurement matrix
        self.H = np.eye(4, 8)

        # Process noise covariance
        self.Q = np.eye(8)
        self.Q[0:4, 0:4] *= 1.0
        self.Q[4:8, 4:8] *= 0.01

        # Measurement noise covariance
        self.R = np.eye(4)
        self.R[0, 0] *= 1.0   # cx
        self.R[1, 1] *= 1.0   # cy
        self.R[2, 2] *= 10.0  # w (less certain)
        self.R[3, 3] *= 10.0  # h (less certain)

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize state from first measurement [cx, cy, w, h]."""
        mean = np.zeros(8)
        mean[:4] = measurement
        # Initialize velocity to zero
        covariance = np.eye(8) * 10.0
        covariance[4:, 4:] *= 100.0  # High uncertainty on velocity
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict next state."""
        mean = self.F @ mean
        covariance = self.F @ covariance @ self.F.T + self.Q
        return mean, covariance

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Update state with measurement."""
        innovation = measurement - self.H @ mean
        S = self.H @ covariance @ self.H.T + self.R
        K = covariance @ self.H.T @ np.linalg.inv(S)
        mean = mean + K @ innovation
        covariance = (np.eye(8) - K @ self.H) @ covariance
        return mean, covariance


class Track:
    """Single tracked object (worker)."""

    _id_counter = 0  # only for Tracks created outside a ByteTracker

    def __init__(self, detection: Dict[str, Any], kf: KalmanFilter, track_id: Optional[int] = None):
        if track_id is None:
            Track._id_counter += 1
            track_id = Track._id_counter
        self.track_id = track_id
        self.worker_label = f"W-{track_id:03d}"

        # Kalman filter
        bbox = detection["bbox"]  # [x1, y1, x2, y2]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        measurement = np.array([cx, cy, w, h], dtype=np.float64)
        self.mean, self.covariance = kf.initiate(measurement)
        self.last_bbox: List[float] = list(map(float, bbox))  # last measured (not predicted) box
        self.kf = kf

        # State lifecycle
        self.state = "tentative"  # tentative | confirmed | lost
        self.hits = 1
        self.age = 0
        self.time_since_update = 0

        # Confirmation / deletion thresholds
        self.confirm_hits = 3
        self.max_lost_age = 30

        # Detection metadata
        self.confidence = detection.get("confidence", 0.0)
        self.ppe_status = detection.get("ppe_status", {})
        self.missing_ppe = detection.get("missing_ppe", [])
        self.compliant = detection.get("compliant", True)
        self.risk_level = detection.get("risk_level", "LOW")
        self.has_cell_phone = bool(detection.get("has_cell_phone", False))

        # Smoothed PPE state: item -> {"label", "score", "missing"}
        self.ppe_smooth: Dict[str, Dict[str, Any]] = {}
        self._apply_ppe_evidence(detection)

        # Compliance history for temporal smoothing
        self.compliance_history: List[bool] = [self.compliant]
        self.ppe_history: List[Dict] = []

        # Trail positions for motion visualization
        self.trail: List[Tuple[float, float]] = [(cx, cy)]
        self.max_trail_length = 20

        # Timestamp
        self.created_at = time.time()
        self.last_update_at = time.time()

    def _apply_ppe_evidence(self, detection: Dict[str, Any]) -> None:
        """
        Fold this frame's per-item PPE evidence into the track's smoothed state and derive
        missing_ppe / compliant / risk_level from it. Detections without "ppe_evidence"
        (older callers, HSV-only paths) keep their per-frame values unchanged.
        """
        evidence = detection.get("ppe_evidence")
        if not isinstance(evidence, dict):
            return

        for item, st in self.ppe_smooth.items():
            if item not in evidence:
                st["score"] *= PPE_NO_EVIDENCE_DECAY
        for item, ev in evidence.items():
            st = self.ppe_smooth.setdefault(item, {"label": ev.get("label", f"NO-{item}"), "score": 0.0, "missing": False})
            e = ev.get("evidence")
            if e is None:
                st["score"] *= PPE_NO_EVIDENCE_DECAY
            else:
                st["score"] = (1.0 - PPE_EMA_ALPHA) * st["score"] + PPE_EMA_ALPHA * float(e)

        for item, st in self.ppe_smooth.items():
            if not st["missing"] and st["score"] >= PPE_MISSING_ON:
                st["missing"] = True
            elif st["missing"] and st["score"] <= PPE_MISSING_OFF:
                st["missing"] = False

        self.missing_ppe = [st["label"] for item, st in self.ppe_smooth.items() if st["missing"]]
        self.compliant = not self.missing_ppe
        status = dict(self.ppe_status or {})
        for item, st in self.ppe_smooth.items():
            if isinstance(status.get(item), dict):
                status[item] = {**status[item], "detected": not st["missing"], "smoothed_score": round(st["score"], 3)}
        self.ppe_status = status
        if any(self.ppe_smooth.get(t, {}).get("missing") for t in ("hardhat", "vest")):
            self.risk_level = "HIGH"
        elif self.missing_ppe:
            self.risk_level = "MEDIUM"
        else:
            self.risk_level = "LOW"

    def predict(self):
        """Predict next position using Kalman filter."""
        # Size velocity comes from box-shape changes (a person bending, sitting, a detection
        # switching between partial and full body). Extrapolating it can drive the predicted
        # width/height to zero or negative, after which IoU matching fails and the person gets
        # a new ID. Drop size velocity that would more than halve the box in one step.
        for size_i, vel_i in ((2, 6), (3, 7)):
            if self.mean[size_i] + self.mean[vel_i] < 0.5 * self.mean[size_i]:
                self.mean[vel_i] = 0.0
        self.mean, self.covariance = self.kf.predict(self.mean, self.covariance)
        self.mean[2] = max(self.mean[2], 1.0)
        self.mean[3] = max(self.mean[3], 1.0)
        self.age += 1
        self.time_since_update += 1

    def update(self, detection: Dict[str, Any]):
        """Update track with new detection."""
        bbox = detection["bbox"]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        measurement = np.array([cx, cy, w, h], dtype=np.float64)

        self.mean, self.covariance = self.kf.update(self.mean, self.covariance, measurement)
        self.last_bbox = list(map(float, bbox))

        self.hits += 1
        self.time_since_update = 0
        self.last_update_at = time.time()

        # Update metadata
        self.confidence = detection.get("confidence", self.confidence)
        self.ppe_status = detection.get("ppe_status", self.ppe_status)
        self.missing_ppe = detection.get("missing_ppe", self.missing_ppe)
        self.compliant = detection.get("compliant", self.compliant)
        self.risk_level = detection.get("risk_level", self.risk_level)
        self.has_cell_phone = bool(detection.get("has_cell_phone", False))
        self._apply_ppe_evidence(detection)

        # Compliance history
        self.compliance_history.append(self.compliant)
        if len(self.compliance_history) > 30:
            self.compliance_history = self.compliance_history[-30:]

        # Trail
        self.trail.append((cx, cy))
        if len(self.trail) > self.max_trail_length:
            self.trail = self.trail[-self.max_trail_length:]

        # State transition (a re-acquired lost track is confirmed again)
        if self.state == "lost":
            self.state = "confirmed"
        elif self.state == "tentative" and self.hits >= self.confirm_hits:
            self.state = "confirmed"

    def mark_lost(self):
        """Mark track as lost (no matching detection)."""
        if self.state == "confirmed":
            self.state = "lost"

    @property
    def is_deleted(self) -> bool:
        """Should this track be removed?"""
        if self.state == "tentative" and self.time_since_update > 3:
            return True
        if self.state == "lost" and self.time_since_update > self.max_lost_age:
            return True
        return False

    def get_bbox_xyxy(self) -> List[float]:
        """Get current predicted bounding box in [x1, y1, x2, y2] format."""
        cx, cy, w, h = self.mean[:4]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity (vx, vy) in pixels/frame."""
        return (round(float(self.mean[4]), 2), round(float(self.mean[5]), 2))

    def get_compliance_score(self) -> float:
        """Rolling compliance score (0-100%) over recent history."""
        if not self.compliance_history:
            return 100.0
        window = self.compliance_history[-10:]
        return round((sum(window) / len(window)) * 100, 1)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize track state for API response."""
        vx, vy = self.get_velocity()
        return {
            "track_id": self.track_id,
            "worker_id": self.worker_label,
            "bbox": self.get_bbox_xyxy(),
            "bbox_xywh": [round(float(v), 1) for v in self.mean[:4]],
            "confidence": round(self.confidence, 3),
            "velocity": [vx, vy],
            "ppe_status": self.ppe_status,
            "missing_ppe": self.missing_ppe,
            "compliant": self.compliant,
            "compliance_score": self.get_compliance_score(),
            "risk_level": self.risk_level,
            "has_cell_phone": self.has_cell_phone,
            "state": self.state,
            "track_age": self.age,
            "hits": self.hits,
            "trail": [{"x": round(t[0], 1), "y": round(t[1], 1)} for t in self.trail[-15:]],
            "is_new": self.hits <= 3,
            "just_violated": (
                len(self.compliance_history) >= 2
                and not self.compliance_history[-1]
                and self.compliance_history[-2]
            ),
            "just_compliant": (
                len(self.compliance_history) >= 2
                and self.compliance_history[-1]
                and not self.compliance_history[-2]
            ),
        }


class ByteTracker:
    """
    ByteTrack-style multi-object tracker.

    Associates detections to tracks using IoU-based cost matrix
    and Hungarian algorithm. Maintains persistent worker IDs
    across frames with Kalman filter prediction.
    """

    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 30):
        self.tracks: List[Track] = []
        self.kf = KalmanFilter()
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.frame_count = 0
        # IDs are per tracker: each camera / video stream numbers its own workers, and
        # resetting one stream must not renumber another.
        self._next_id = 0

    def _new_track(self, detection: Dict[str, Any]) -> Track:
        self._next_id += 1
        return Track(detection, self.kf, track_id=self._next_id)

    def update(self, workers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a new frame's worker detections and return tracked workers.

        Args:
            workers: List of worker dicts from YOLODetector.analyze_workers()
                     Each must have "bbox" key with [x1, y1, x2, y2].

        Returns:
            List of tracked worker dicts with persistent IDs, trails, etc.
        """
        self.frame_count += 1

        # Step 1: Predict all existing tracks forward
        for track in self.tracks:
            track.predict()

        # Step 2: Associate detections to tracks
        if len(self.tracks) == 0:
            # All detections become new tracks
            for det in workers:
                self.tracks.append(self._new_track(det))
        elif len(workers) == 0:
            # No detections — mark all tracks as lost or delete tentative
            for track in self.tracks:
                if track.state == "confirmed":
                    track.mark_lost()
                elif track.state == "tentative":
                    track.time_since_update += 3
        else:
            # Build IoU cost matrix
            cost_matrix = self._compute_iou_cost(self.tracks, workers)
            matched_tracks, matched_dets, unmatched_tracks, unmatched_dets = self._associate(
                cost_matrix, self.tracks, workers
            )

            # Second stage: a fall turns a tall box into a wide one, so IoU
            # collapses even though it is the same person. Recover those
            # pairs by normalized center distance before spawning new IDs.
            extra_t, extra_d = self._associate_by_center(
                self.tracks, workers, unmatched_tracks, unmatched_dets
            )
            matched_tracks += extra_t
            matched_dets += extra_d
            unmatched_tracks = [t for t in unmatched_tracks if t not in extra_t]
            unmatched_dets = [d for d in unmatched_dets if d not in extra_d]

            # Update matched tracks
            for t_idx, d_idx in zip(matched_tracks, matched_dets):
                self.tracks[t_idx].update(workers[d_idx])

            # Mark unmatched tracks as lost
            for t_idx in unmatched_tracks:
                if self.tracks[t_idx].state == "confirmed":
                    self.tracks[t_idx].mark_lost()
                elif self.tracks[t_idx].state == "tentative":
                    self.tracks[t_idx].time_since_update += 2

            # Create new tracks for unmatched detections
            for d_idx in unmatched_dets:
                self.tracks.append(self._new_track(workers[d_idx]))

        # Step 3: Remove deleted tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted]

        # Step 4: Deduplicate overlapping tracks
        self._deduplicate_tracks(iou_thresh=0.50)

        # Step 5: Return active tracks that were updated recently (time_since_update <= 1)
        # Require confirmed state or hits >= 2 (to filter single-frame noise glitches)
        active = [
            t for t in self.tracks
            if (t.state == "confirmed" or t.hits >= 2 or self.frame_count <= 2)
            and t.time_since_update <= 1
        ]
        return [t.to_dict() for t in active]

    def _deduplicate_tracks(self, iou_thresh: float = 0.50):
        """
        Merge/suppress active tracks that heavily overlap with each other,
        keeping the track with higher hits / longer history.
        """
        active_tracks = [t for t in self.tracks if t.time_since_update <= 2]
        if len(active_tracks) <= 1:
            return

        sorted_tracks = sorted(active_tracks, key=lambda t: (t.hits, t.age), reverse=True)
        to_delete = set()

        for i in range(len(sorted_tracks)):
            if sorted_tracks[i].track_id in to_delete:
                continue
            bbox_i = sorted_tracks[i].get_bbox_xyxy()

            for j in range(i + 1, len(sorted_tracks)):
                if sorted_tracks[j].track_id in to_delete:
                    continue
                bbox_j = sorted_tracks[j].get_bbox_xyxy()

                iou = self._iou(bbox_i, bbox_j)
                if iou >= iou_thresh:
                    to_delete.add(sorted_tracks[j].track_id)

        if to_delete:
            self.tracks = [t for t in self.tracks if t.track_id not in to_delete]

    def _compute_iou_cost(self, tracks: List[Track], detections: List[Dict]) -> np.ndarray:
        """Compute IoU cost matrix between tracks and detections."""
        n_tracks = len(tracks)
        n_dets = len(detections)
        cost = np.zeros((n_tracks, n_dets))

        for t_idx, track in enumerate(tracks):
            t_bbox = track.get_bbox_xyxy()
            for d_idx, det in enumerate(detections):
                d_bbox = det["bbox"]
                iou = self._iou(t_bbox, d_bbox)
                cost[t_idx, d_idx] = 1.0 - iou  # Cost = 1 - IoU

        return cost

    def _associate(
        self,
        cost_matrix: np.ndarray,
        tracks: List[Track],
        detections: List[Dict],
    ) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Associate tracks to detections using Hungarian algorithm."""
        n_tracks, n_dets = cost_matrix.shape

        if HAS_SCIPY:
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
        else:
            row_indices, col_indices = self._greedy_assignment(cost_matrix)

        matched_tracks = []
        matched_dets = []
        unmatched_tracks = list(range(n_tracks))
        unmatched_dets = list(range(n_dets))

        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] > (1.0 - self.iou_threshold):
                continue  # IoU too low, skip this match
            matched_tracks.append(r)
            matched_dets.append(c)
            if r in unmatched_tracks:
                unmatched_tracks.remove(r)
            if c in unmatched_dets:
                unmatched_dets.remove(c)

        return matched_tracks, matched_dets, unmatched_tracks, unmatched_dets

    CENTER_MATCH_RATIO = 0.75  # max center distance, in units of the track's longer side

    def _associate_by_center(
        self,
        tracks: List[Track],
        detections: List[Dict],
        unmatched_tracks: List[int],
        unmatched_dets: List[int],
    ) -> Tuple[List[int], List[int]]:
        """Greedy center-distance matching for pairs IoU could not link.

        Distances are measured from the track's last *measured* box: right after a sudden
        shape change the Kalman velocity is unreliable and the predicted box can be far off.
        Tracks seen only once are not eligible, so a one-frame blip cannot steal a detection.
        """
        candidates = []
        for t_idx in unmatched_tracks:
            track = tracks[t_idx]
            if track.hits < 2:
                continue
            tx1, ty1, tx2, ty2 = track.last_bbox
            scale = max(tx2 - tx1, ty2 - ty1, 1e-6)
            tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
            for d_idx in unmatched_dets:
                dx1, dy1, dx2, dy2 = detections[d_idx]["bbox"]
                dist = np.hypot((dx1 + dx2) / 2.0 - tcx, (dy1 + dy2) / 2.0 - tcy) / scale
                if dist < self.CENTER_MATCH_RATIO:
                    candidates.append((dist, t_idx, d_idx))

        candidates.sort()
        used_t, used_d = set(), set()
        out_t, out_d = [], []
        for _, t_idx, d_idx in candidates:
            if t_idx in used_t or d_idx in used_d:
                continue
            used_t.add(t_idx)
            used_d.add(d_idx)
            out_t.append(t_idx)
            out_d.append(d_idx)
        return out_t, out_d

    def _greedy_assignment(self, cost_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
        """Greedy matching fallback when scipy is not available."""
        n_tracks, n_dets = cost_matrix.shape
        rows = []
        cols = []
        used_rows = set()
        used_cols = set()

        # Flatten and sort by cost (ascending)
        indices = []
        for i in range(n_tracks):
            for j in range(n_dets):
                indices.append((cost_matrix[i, j], i, j))
        indices.sort()

        for cost, r, c in indices:
            if r in used_rows or c in used_cols:
                continue
            rows.append(r)
            cols.append(c)
            used_rows.add(r)
            used_cols.add(c)

        return rows, cols

    @staticmethod
    def _iou(bbox_a: List[float], bbox_b: List[float]) -> float:
        """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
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

    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.frame_count = 0
        self._next_id = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get tracker statistics."""
        confirmed = sum(1 for t in self.tracks if t.state == "confirmed")
        tentative = sum(1 for t in self.tracks if t.state == "tentative")
        lost = sum(1 for t in self.tracks if t.state == "lost")
        return {
            "total_tracks": len(self.tracks),
            "confirmed": confirmed,
            "tentative": tentative,
            "lost": lost,
            "frame_count": self.frame_count,
            "total_ids_assigned": self._next_id,
        }


# ── Module-level singleton ──────────────────────────────────────────────────
_tracker_instance: Optional[ByteTracker] = None


def get_tracker() -> ByteTracker:
    """Get or create the singleton ByteTracker instance."""
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = ByteTracker()
    return _tracker_instance
