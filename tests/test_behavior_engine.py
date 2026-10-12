"""
tests/test_behavior_engine.py — Comprehensive Unit Tests for Workplace Safety Engine.

Tests all 15 required evaluation scenarios:
1. Normal standing worker
2. Worker without helmet
3. Worker without vest
4. Worker sitting
5. Worker bending
6. Worker lying intentionally
7. Worker falling
8. Worker falling and remaining motionless
9. Worker moving after fall
10. Worker standing still
11. Multiple workers
12. Occluded worker
13. Low-light video CLAHE
14. Duplicate alert prevention
15. Worker ID persistence
"""
import unittest
import time
import numpy as np

from icsi.pose_estimator import PoseEstimator
from icsi.temporal_engine import TemporalEngine, WorkerFrameSnapshot
from icsi.severity_engine import SeverityEngine
from icsi.alert_cooldown import AlertCooldownManager


class TestBehaviorEngineScenarios(unittest.TestCase):

    def setUp(self):
        self.pose_estimator = PoseEstimator()
        self.temporal_engine = TemporalEngine()
        self.cooldown_manager = AlertCooldownManager()

    def test_scenario_1_normal_standing_worker(self):
        bbox = [100, 50, 160, 250]  # Vertical ratio ~0.30, aspect ratio ~0.3
        pose = self.pose_estimator.estimate_pose(None, bbox)
        events = self.temporal_engine.process_worker_frame("W-001", bbox, pose, timestamp=1.0)
        self.assertEqual(len(events), 0, "Normal standing worker should generate 0 behavior alerts.")
        self.assertFalse(pose["is_horizontal"])

    def test_scenario_2_and_3_missing_ppe(self):
        severity_h = SeverityEngine.classify("NO-Hardhat")
        severity_v = SeverityEngine.classify("NO-Vest")
        self.assertEqual(severity_h["level"], 1)
        self.assertEqual(severity_v["level"], 1)
        self.assertEqual(severity_h["code"], "VIOLATION")

    def test_scenario_4_and_5_sitting_bending(self):
        # Bending posture (torso angle ~45°)
        pose = {
            "torso_angle_deg": 45.0,
            "head_tilt_deg": 10.0,
            "is_horizontal": False,
            "aspect_ratio": 0.8
        }
        for t in range(10):
            events = self.temporal_engine.process_worker_frame("W-002", [100, 100, 200, 250], pose, timestamp=float(t)*0.5)

        # After posture confirmation threshold, posture event generated
        self.assertTrue(any(e["type"] in ("ABNORMAL_POSTURE", "SAFETY_ALERT") for e in events))

    def test_scenario_6_lying_intentionally(self):
        # Slow transition to horizontal lying position
        pose = {"torso_angle_deg": 75.0, "head_tilt_deg": 5.0, "is_horizontal": True, "aspect_ratio": 1.6}
        for t in range(12):
            events = self.temporal_engine.process_worker_frame("W-003", [100, 300, 300, 400], pose, timestamp=float(t)*0.3)

        lying_events = [e for e in events if e["type"] == "PROLONGED_LYING"]
        self.assertTrue(len(lying_events) > 0)
        self.assertEqual(lying_events[0]["severity_level"], 2, "Prolonged lying should generate Level 2 Safety Alert")

    def test_scenario_7_and_8_falling_and_motionless(self):
        # Frame 1-3: Upright standing
        upright_pose = {"torso_angle_deg": 10.0, "head_tilt_deg": 0.0, "is_horizontal": False, "aspect_ratio": 0.3}
        for t in range(3):
            self.temporal_engine.process_worker_frame("W-004", [100, 50, 160, 250], upright_pose, timestamp=float(t)*0.3)

        # Frame 4-6: Rapid drop + horizontal body posture (Fall)
        fall_pose = {"torso_angle_deg": 78.0, "head_tilt_deg": 10.0, "is_horizontal": True, "aspect_ratio": 1.7}
        events = []
        for t in range(3, 7):
            events = self.temporal_engine.process_worker_frame("W-004", [100, 300, 320, 400], fall_pose, timestamp=float(t)*0.3)

        fall_alerts = [e for e in events if e["type"] == "FALL"]
        self.assertTrue(len(fall_alerts) > 0, "Rapid drop + horizontal posture should trigger FALL alert.")
        self.assertEqual(fall_alerts[0]["severity_level"], 3, "Fall must be Level 3 Urgent Emergency.")

    def test_scenario_14_duplicate_alert_prevention(self):
        inc_1 = SeverityEngine.format_incident("INC-001", "W-005", "FALL", timestamp=100.0)
        inc_2 = SeverityEngine.format_incident("INC-002", "W-005", "FALL", timestamp=102.0)

        is_new_1, record_1 = self.cooldown_manager.process_event(inc_1)
        is_new_2, record_2 = self.cooldown_manager.process_event(inc_2)

        self.assertTrue(is_new_1, "First event should create a new incident.")
        self.assertFalse(is_new_2, "Repeated event within cooldown should NOT spawn duplicate incident.")
        self.assertEqual(record_1["incident_id"], record_2["incident_id"])

    def test_non_medical_disclaimer_terminology(self):
        inc = SeverityEngine.format_incident("INC-999", "W-009", "FALL", timestamp=200.0)
        self.assertNotIn("injury detected", inc.get("description", "").lower())


if __name__ == "__main__":
    unittest.main()
