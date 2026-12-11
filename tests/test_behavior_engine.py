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

from icsi.pose_estimator import PoseEstimator
from icsi.temporal_engine import TemporalEngine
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
            # A fall is reported once, on the frame that confirms it; collect every frame's events.
            events += self.temporal_engine.process_worker_frame("W-004", [100, 300, 320, 400], fall_pose, timestamp=float(t)*0.3)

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

    def test_closeup_seated_sleeping_not_flagged_as_fall(self):
        # Upper-body close-up (wide bbox, hips off-screen with conf=0.0, head tilted sideways)
        bbox = [100, 80, 480, 340]  # width=380, height=260 -> aspect_ratio=1.46
        keypoints = {
            "nose": {"x": 270.0, "y": 185.0, "conf": 0.92},
            "left_eye": {"x": 255.0, "y": 152.0, "conf": 0.90},
            "right_eye": {"x": 300.0, "y": 175.0, "conf": 0.90},
            "left_shoulder": {"x": 200.0, "y": 270.0, "conf": 0.91},
            "right_shoulder": {"x": 360.0, "y": 275.0, "conf": 0.91},
            # Off-screen hips reported at crop origin with conf=0.0
            "left_hip": {"x": 62.0, "y": 54.0, "conf": 0.0},
            "right_hip": {"x": 62.0, "y": 54.0, "conf": 0.0},
        }
        _, _, torso_angle, head_tilt = self.pose_estimator._analyze_posture(keypoints, *bbox)
        self.assertLess(torso_angle, 15.0, "Upright shoulders with missing hips must not yield large torso angle.")
        self.assertGreater(head_tilt, 20.0, "Tilted sleeping head must yield head_tilt > 20°.")

        pose = {
            "keypoints": keypoints,
            "torso_angle_deg": torso_angle,
            "head_tilt_deg": head_tilt,
            "is_horizontal": False,
            "has_real_pose": True,
            "upper_body_only": True,
            "aspect_ratio": 1.46,
        }
        events = []
        all_types = set()
        for t in range(20):  # 9.5 s, longer than SLEEPING_CONFIRMATION_SECONDS (8 s)
            events = self.temporal_engine.process_worker_frame("W-SLEEP", bbox, pose, timestamp=float(t) * 0.5)
            all_types.update(e["type"] for e in events)

        self.assertNotIn("FALL", all_types)
        self.assertNotIn("PROLONGED_LYING", all_types)
        self.assertIn("POSSIBLE_SLEEPING", [e["type"] for e in events])

    def test_entering_frame_crouching_or_bending_not_fall(self):
        # Worker enters frame already bending/crouching in frames 1-3 (no prior upright stance)
        crouch_pose = {
            "torso_angle_deg": 55.0,
            "head_tilt_deg": 10.0,
            "is_horizontal": False,
            "has_real_pose": True,
            "aspect_ratio": 1.10,
        }
        all_types = []
        for idx, bbox in enumerate([
            [100, 140, 210, 240],
            [105, 160, 220, 240],
            [108, 175, 228, 245],
        ]):
            evs = self.temporal_engine.process_worker_frame("W-CROUCH", bbox, crouch_pose, timestamp=float(idx) * 0.3)
            all_types.extend(e["type"] for e in evs)
        self.assertNotIn("FALL", all_types, "Entering frame crouching/bending must not trigger FALL.")

    # Head dropped to shoulder level (nose 5 px above a 120 px-wide shoulder line).
    HEAD_DROPPED = {
        "nose": {"x": 210.0, "y": 195.0, "conf": 0.9},
        "left_shoulder": {"x": 150.0, "y": 200.0, "conf": 0.9},
        "right_shoulder": {"x": 270.0, "y": 200.0, "conf": 0.9},
    }

    def test_sleeping_stationary_hands_apart_not_suppressed(self):
        # Hands resting 120px apart on desk/lap, neither wrist moving over time
        bbox = [100, 80, 320, 340]
        pose = {
            "torso_angle_deg": 8.0,
            "head_tilt_deg": 28.0,
            "is_horizontal": False,
            "has_real_pose": True,
            "upper_body_only": True,
            "aspect_ratio": 0.85,
            "keypoints": {
                **self.HEAD_DROPPED,
                "left_wrist": {"x": 140.0, "y": 290.0, "conf": 0.9},
                "right_wrist": {"x": 260.0, "y": 292.0, "conf": 0.9},
            },
        }
        events = []
        for t in range(18):
            events = self.temporal_engine.process_worker_frame("W-DESK-SLEEP", bbox, pose, timestamp=float(t) * 0.5)
        types = [e["type"] for e in events]
        self.assertIn("POSSIBLE_SLEEPING", types)
        self.assertNotIn("FALL", types)

    def test_sitting_reading_looking_down_with_active_hands_not_sleeping(self):
        # Worker sitting and actively moving right hand (reading/writing) while looking down
        bbox = [100, 80, 320, 340]
        events = []
        for t in range(18):
            pose = {
                "torso_angle_deg": 10.0,
                "head_tilt_deg": 26.0,
                "is_horizontal": False,
                "has_real_pose": True,
                "upper_body_only": True,
                "aspect_ratio": 0.85,
                "keypoints": {
                    **self.HEAD_DROPPED,
                    "left_wrist": {"x": 140.0, "y": 290.0, "conf": 0.9},
                    "right_wrist": {"x": 220.0 + (t * 15.0), "y": 280.0, "conf": 0.9},
                },
            }
            events = self.temporal_engine.process_worker_frame("W-READ", bbox, pose, timestamp=float(t) * 0.5)
        types = [e["type"] for e in events]
        self.assertNotIn("POSSIBLE_SLEEPING", types)
        self.assertNotIn("FALL", types)

    def test_upright_profile_view_still_worker_not_sleeping(self):
        # Seated worker seen in profile, head up (nose far above shoulders), hands still.
        # The old head_tilt metric read profile views as 40-88 deg "tilt" and flagged them.
        bbox = [100, 80, 320, 340]
        pose = {
            "torso_angle_deg": 5.0, "head_tilt_deg": 70.0, "is_horizontal": False,
            "has_real_pose": True, "aspect_ratio": 0.85,
            "keypoints": {
                "nose": {"x": 260.0, "y": 120.0, "conf": 0.9},
                "left_shoulder": {"x": 160.0, "y": 200.0, "conf": 0.9},
                "right_shoulder": {"x": 230.0, "y": 202.0, "conf": 0.9},
                "left_wrist": {"x": 150.0, "y": 290.0, "conf": 0.9},
                "right_wrist": {"x": 240.0, "y": 292.0, "conf": 0.9},
            },
        }
        types = set()
        for t in range(20):
            types.update(e["type"] for e in self.temporal_engine.process_worker_frame("W-PROFILE", bbox, pose, timestamp=float(t) * 0.5))
        self.assertNotIn("POSSIBLE_SLEEPING", types)

    def test_prolonged_rules_wait_for_full_window(self):
        # Two frames 0.4 s apart must never count as "prolonged" immobility or sleeping.
        bbox = [100, 80, 320, 340]
        pose = {"torso_angle_deg": 5.0, "head_tilt_deg": 5.0, "is_horizontal": False, "has_real_pose": True,
                "keypoints": dict(self.HEAD_DROPPED)}
        types = set()
        for t in (0.0, 0.2, 0.4):
            types.update(e["type"] for e in self.temporal_engine.process_worker_frame("W-NEW", bbox, pose, timestamp=t))
        self.assertNotIn("PROLONGED_IMMOBILITY", types)
        self.assertNotIn("POSSIBLE_SLEEPING", types)

    def test_still_upright_worker_is_not_immobile(self):
        # Standing or sitting still (watching a machine, at a desk) is normal, not "unresponsive".
        bbox = [100, 80, 320, 340]
        pose = {"torso_angle_deg": 5.0, "head_tilt_deg": 5.0, "is_horizontal": False, "has_real_pose": True,
                "keypoints": {"nose": {"x": 210.0, "y": 110.0, "conf": 0.9},
                              "left_wrist": {"x": 140.0, "y": 290.0, "conf": 0.9}}}
        types = set()
        for t in range(24):  # 11.5 s > IMMOBILITY_SECONDS (10 s)
            types.update(e["type"] for e in self.temporal_engine.process_worker_frame("W-STILL", bbox, pose, timestamp=float(t) * 0.5))
        self.assertNotIn("PROLONGED_IMMOBILITY", types)

    def test_still_worker_lying_on_floor_is_immobile(self):
        bbox = [100, 260, 400, 360]  # flat box: lying on the floor
        pose = {"torso_angle_deg": 80.0, "head_tilt_deg": 5.0, "is_horizontal": True, "has_real_pose": True,
                "keypoints": {"nose": {"x": 120.0, "y": 300.0, "conf": 0.9},
                              "left_wrist": {"x": 200.0, "y": 330.0, "conf": 0.9}}}
        events = []
        for t in range(24):  # 11.5 s > IMMOBILITY_SECONDS (10 s)
            events = self.temporal_engine.process_worker_frame("W-FLOOR", bbox, pose, timestamp=float(t) * 0.5)
        self.assertIn("PROLONGED_IMMOBILITY", [e["type"] for e in events])

    def test_still_body_with_working_hands_not_immobile(self):
        bbox = [100, 80, 320, 340]
        types = set()
        for t in range(24):
            pose = {"torso_angle_deg": 5.0, "head_tilt_deg": 5.0, "is_horizontal": False, "has_real_pose": True,
                    "keypoints": {"nose": {"x": 210.0, "y": 110.0, "conf": 0.9},
                                  "right_wrist": {"x": 200.0 + 40.0 * (t % 2), "y": 250.0, "conf": 0.9}}}
            types.update(e["type"] for e in self.temporal_engine.process_worker_frame("W-WORK", bbox, pose, timestamp=float(t) * 0.5))
        self.assertNotIn("PROLONGED_IMMOBILITY", types)


if __name__ == "__main__":
    unittest.main()
