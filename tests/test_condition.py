"""
tests/test_condition.py — Tests for Worker Condition Monitor.
"""
import pytest
from icsi.condition.features import get_torso_angle, get_head_drop_speed
from icsi.condition.state_machine import ConditionStateMachine

def test_get_torso_angle():
    # Mock keypoints: Nose(0), LShoulder(5), RShoulder(6), LHip(11), RHip(12)
    # Standing straight
    kpts = [[0,0]] * 17
    kpts[5] = [40, 50]
    kpts[6] = [60, 50]
    kpts[11] = [45, 100]
    kpts[12] = [55, 100]
    conf = [1.0] * 17
    
    angle = get_torso_angle(kpts, conf)
    assert angle is not None
    assert angle == pytest.approx(0.0, abs=1.0) # Vertical (0 degrees)
    
    # Lying horizontal
    kpts[5] = [50, 40]
    kpts[6] = [50, 60]
    kpts[11] = [100, 45]
    kpts[12] = [100, 55]
    
    angle = get_torso_angle(kpts, conf)
    assert angle is not None
    assert angle == pytest.approx(90.0, abs=1.0) # Horizontal (90 degrees)

def test_head_drop_speed():
    # History of dicts. Only nose (0) is confident.
    hist = [
        {"timestamp_s": 0.0, "bbox": [0,0,50,100], "keypoints": [[0, 50]] + [[0,0]]*16, "keypoints_conf": [1.0] + [0.0]*16},
        {"timestamp_s": 0.5, "bbox": [0,0,50,100], "keypoints": [[0, 100]] + [[0,0]]*16, "keypoints_conf": [1.0] + [0.0]*16},
        {"timestamp_s": 1.0, "bbox": [0,0,50,100], "keypoints": [[0, 150]] + [[0,0]]*16, "keypoints_conf": [1.0] + [0.0]*16}
    ]
    # Dropped 100px in 1.0s. Body height is 100px.
    # Speed = (100 / 100) / 1.0 = 1.0 body heights/sec
    speed = get_head_drop_speed(hist, 1.0)
    assert speed == pytest.approx(1.0, abs=0.1)

def test_state_machine_fall_detection():
    sm = ConditionStateMachine(fps=1.0)
    # Mock config to make it easy to trigger
    sm.config["fall_detection"]["angle_threshold_deg"] = 45.0
    sm.config["fall_detection"]["head_drop_speed_threshold_bhs"] = 0.5
    sm.config["fall_detection"]["aspect_ratio_inversion_threshold"] = 1.1
    sm.rest_zones = [] # No rest zones
    
    # Standing
    w = {
        "worker_id": "W1",
        "bbox": [10, 10, 50, 100], # w=40, h=90 -> ar=0.44
        "keypoints": [[0, 10]]*17, # head at y=10
        "keypoints_conf": [1.0]*17
    }
    w["keypoints"][5] = [20, 20]; w["keypoints"][6] = [40, 20] # shoulders
    w["keypoints"][11] = [25, 80]; w["keypoints"][12] = [35, 80] # hips
    
    sm.update([w], 0.0)
    assert sm.tracks["W1"]["state"] == "UPRIGHT"
    assert not sm.get_alerts()
    
    # Fallen
    w2 = {
        "worker_id": "W1",
        "bbox": [10, 80, 100, 120], # w=90, h=40 -> ar=2.25
        "keypoints": [[0, 110]]*17, # head at y=110
        "keypoints_conf": [1.0]*17
    }
    w2["keypoints"][5] = [20, 100]; w2["keypoints"][6] = [20, 120]
    w2["keypoints"][11] = [80, 105]; w2["keypoints"][12] = [80, 115]
    
    sm.update([w2], 1.0)
    
    # AR inversion = 2.25 / 0.44 = 5.1 > 1.1 (Signal 1)
    # Head drop speed = (110 - 10) / 90 (old height) / 1.0 = 100 / 90 = 1.11 > 0.5 (Signal 2)
    # Angle > 45 (Signal 3)
    
    alerts = sm.get_alerts()
    assert len(alerts) == 1
    assert alerts[0]["type"] == "WORKER_FALL"
    assert sm.tracks["W1"]["state"] == "FALL_DETECTED"
    
def test_state_machine_inactivity():
    sm = ConditionStateMachine(fps=1.0)
    sm.config["inactivity"]["duration_threshold_s"] = 2.0
    sm.config["inactivity"]["max_displacement_px"] = 10.0
    
    alerts_fired = []
    # Standing still for 3 seconds
    for t in [0.0, 1.0, 2.0, 3.0]:
        w = {
            "worker_id": "W2",
            "bbox": [10, 10, 50, 100], 
        }
        sm.update([w], t)
        alerts_fired.extend(sm.get_alerts())
        
        
    assert len(alerts_fired) > 0
    assert alerts_fired[0]["type"] == "PROLONGED_INACTIVITY"
    assert sm.tracks["W2"]["state"] == "INACTIVE"

def test_state_machine_fall_in_rest_zone():
    sm = ConditionStateMachine(fps=1.0)
    # Define a large rest zone
    sm.rest_zones = [__import__("numpy").array([[0,0], [1000,0], [1000,1000], [0,1000]], dtype=__import__("numpy").int32).reshape((-1, 1, 2))]
    sm.config["fall_detection"]["angle_threshold_deg"] = 45.0
    sm.config["fall_detection"]["head_drop_speed_threshold_bhs"] = 0.5
    sm.config["fall_detection"]["aspect_ratio_inversion_threshold"] = 1.1

    # Case 1: Slow lie down (high angle + high AR inversion, but low drop speed)
    w_slow1 = {
        "worker_id": "WSlow",
        "bbox": [10, 10, 50, 100],
        "keypoints": [[0, 10]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_slow1["keypoints"][5] = [20, 20]; w_slow1["keypoints"][6] = [40, 20]
    w_slow1["keypoints"][11] = [25, 80]; w_slow1["keypoints"][12] = [35, 80]
    
    # 2 seconds later (slow change/sitting in rest zone)
    w_slow2 = {
        "worker_id": "WSlow",
        "bbox": [10, 15, 50, 100],
        "keypoints": [[0, 15]]*17, # Only dropped 5px over 2s (very slow)
        "keypoints_conf": [1.0]*17
    }
    w_slow2["keypoints"][5] = [20, 20]; w_slow2["keypoints"][6] = [40, 20]
    w_slow2["keypoints"][11] = [25, 80]; w_slow2["keypoints"][12] = [35, 80]
    
    sm.update([w_slow1], 0.0)
    sm.update([w_slow2], 2.0)
    
    assert sm.tracks["WSlow"]["state"] == "UPRIGHT", "Slow lie down in rest zone should NOT trigger fall"
    assert not sm.get_alerts()

    # Case 2: Sudden drop (high angle + high drop speed)
    w_fast1 = {
        "worker_id": "WFast",
        "bbox": [10, 10, 50, 100],
        "keypoints": [[0, 10]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_fast1["keypoints"][5] = [20, 20]; w_fast1["keypoints"][6] = [40, 20]
    w_fast1["keypoints"][11] = [25, 80]; w_fast1["keypoints"][12] = [35, 80]
    
    w_fast2 = {
        "worker_id": "WFast",
        "bbox": [10, 80, 100, 120],
        "keypoints": [[0, 110]]*17, # Dropped 100px over 1s. Height = 90. speed = 100/90 / 1.0 = 1.11 (above 0.5 threshold)
        "keypoints_conf": [1.0]*17
    }
    w_fast2["keypoints"][5] = [20, 100]; w_fast2["keypoints"][6] = [20, 120]
    w_fast2["keypoints"][11] = [80, 105]; w_fast2["keypoints"][12] = [80, 115]
    
    sm.update([w_fast1], 0.0)
    sm.update([w_fast2], 1.0)
    
    assert sm.tracks["WFast"]["state"] == "FALL_DETECTED", "Sudden drop in rest zone SHOULD trigger fall"

def test_state_machine_slump_detection():
    sm = ConditionStateMachine(fps=1.0)
    # No rest zones
    sm.rest_zones = []
    
    # 1. Normal bend/crouch (moves afterwards)
    w_bend1 = {
        "worker_id": "WBend",
        "bbox": [10, 10, 50, 100], # width=40, height=90, AR=0.44
        "keypoints": [[0, 10]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_bend2 = {
        "worker_id": "WBend",
        "bbox": [10, 80, 100, 120],
        "keypoints": [[0, 80]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_bend2["keypoints"][5] = [20, 80]; w_bend2["keypoints"][6] = [40, 80] # Shoulders
    w_bend2["keypoints"][11] = [20, 110]; w_bend2["keypoints"][12] = [40, 110] # Hips -> vertical
    # They move slightly in the next 5 seconds
    w_bend3 = {
        "worker_id": "WBend",
        "bbox": [40, 80, 130, 120], # Shifted right by 30px (displacement > 20px)
        "keypoints": [[30, 80]]*17,
        "keypoints_conf": [1.0]*17
    }
    
    sm.update([w_bend1], 0.0)
    sm.update([w_bend2], 1.0)
    assert sm.tracks["WBend"]["state"] == "POSSIBLE_SLUMP"
    
    sm.update([w_bend2], 5.0)
    sm.update([w_bend3], 6.0)
    assert sm.tracks["WBend"]["state"] == "UPRIGHT", "Moving after bending should cancel slump"
    assert not sm.get_alerts()
    
    # 2. Genuine Slump (stays completely still)
    w_slump1 = {
        "worker_id": "WSlump",
        "bbox": [10, 10, 50, 100],
        "keypoints": [[0, 10]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_slump2 = {
        "worker_id": "WSlump",
        "bbox": [10, 80, 100, 120],
        "keypoints": [[0, 80]]*17,
        "keypoints_conf": [1.0]*17
    }
    w_slump2["keypoints"][5] = [20, 80]; w_slump2["keypoints"][6] = [40, 80] # Shoulders
    w_slump2["keypoints"][11] = [20, 110]; w_slump2["keypoints"][12] = [40, 110] # Hips -> vertical
    
    sm.update([w_slump1], 0.0)
    sm.update([w_slump2], 1.0)
    assert sm.tracks["WSlump"]["state"] == "POSSIBLE_SLUMP"
    
    # Still at 5.0 seconds since slump (ts = 1.0 + 5.0 = 6.0)
    sm.update([w_slump2], 6.0)
    
    assert sm.tracks["WSlump"]["state"] == "FALL_DETECTED", "Staying still for 5s after AR inversion should trigger slump fall"
    alerts = sm.get_alerts()
    assert len(alerts) == 1
    assert alerts[0]["type"] == "WORKER_FALL"

def test_fast_fall_foreshortening():
    from icsi.condition.state_machine import ConditionStateMachine
    sm = ConditionStateMachine(fps=1.0)
    sm.rest_zones = []
    
    # Standing
    w1 = {
        "worker_id": "WFast",
        "bbox": [10, 10, 50, 100], # AR = 0.44
        "keypoints": [[0, 10]]*17,
        "keypoints_conf": [1.0]*17
    }
    w1["keypoints"][5] = [20, 20]; w1["keypoints"][6] = [40, 20]
    w1["keypoints"][11] = [25, 80]; w1["keypoints"][12] = [35, 80]
    
    # Fall towards camera
    w2 = {
        "worker_id": "WFast",
        "bbox": [10, 10, 100, 80], # AR = 1.28
        "keypoints": [[0, 50]]*17,
        "keypoints_conf": [1.0]*17
    }
    w2["keypoints"][5] = [20, 60]; w2["keypoints"][6] = [20, 80]
    w2["keypoints"][11] = [80, 65]; w2["keypoints"][12] = [80, 75]
    
    sm.update([w1], 0.0)
    sm.update([w1], 1.0)
    sm.update([w1], 2.0)
    sm.update([w2], 3.0)
    
    # Should trigger fall even if head drop speed is low, because signals >= 2 (Angle + AR inversion)
    hist = sm.tracks["WFast"]["history"]
    speed = get_head_drop_speed(hist, 1.0)
    assert speed < 0.8, f"Speed was {speed}, expected < 0.8"
    assert sm.tracks["WFast"]["state"] == "FALL_DETECTED"


def test_condition_alert_description_is_readable():
    from icsi.condition.alerts import describe_condition_alert
    d = describe_condition_alert({"type": "WORKER_FALL", "worker_id": "W-001",
                                  "metadata": {"type": "SUDDEN_FALL", "torso_angle": 63.6, "head_drop_speed": 1.55}})
    assert d == "Sudden fall of worker W-001 (torso 64° from vertical, head dropped 1.55 body-heights/s)."
    assert "{" not in describe_condition_alert({"type": "WORKER_FALL", "worker_id": "W-2", "metadata": {"type": "SLUMP_AND_STILL"}})
