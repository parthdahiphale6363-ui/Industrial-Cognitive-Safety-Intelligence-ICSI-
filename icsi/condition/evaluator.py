"""
icsi/condition/evaluator.py — Evaluates condition monitor on video datasets.
"""
import glob
import logging
import os

from icsi.condition.pose import PoseAnalyzer
from icsi.condition.state_machine import ConditionStateMachine
from icsi.yolo_detector import get_detector
from icsi.tracker import ByteTracker

logger = logging.getLogger("icsi.condition.evaluator")

def _open_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None

def evaluate_video(video_path: str, max_fps: float = 10.0) -> dict:
    cv2 = _open_cv2()
    if cv2 is None:
        logger.error("OpenCV not available.")
        return {}
        
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        return {}
        
    frame_stride = max(1, int(src_fps / max_fps))
    actual_fps = src_fps / frame_stride
    
    detector = get_detector()
    tracker = ByteTracker()  # own tracker: never disturb live camera tracking
    
    pose_analyzer = PoseAnalyzer()
    state_machine = ConditionStateMachine(fps=actual_fps)
    
    frame_idx = 0
    alerts_fired = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue
            
        timestamp_s = frame_idx / src_fps
        
        # 1. Detect
        analysis = detector.analyze_workers(frame, apply_clahe=False)
        workers = analysis.get("workers", [])
        
        # 2. Track
        tracked_workers = tracker.update(workers)
        
        # 3. Pose estimation
        tracked_workers = pose_analyzer.analyze_poses(frame, tracked_workers)
        
        # 4. State Machine update
        state_machine.update(tracked_workers, timestamp_s)
        new_alerts = state_machine.get_alerts()
        alerts_fired.extend(new_alerts)
        
        frame_idx += 1
        
    cap.release()
    
    duration_hrs = (total_frames / src_fps) / 3600.0
    has_fall = any(a["type"] == "WORKER_FALL" for a in alerts_fired)
    has_unresponsive = any(a["type"] == "WORKER_UNRESPONSIVE" for a in alerts_fired)
    
    return {
        "duration_hrs": duration_hrs,
        "fall_detected": has_fall,
        "unresponsive_detected": has_unresponsive,
        "total_alerts": len(alerts_fired)
    }

def run_evaluation(falls_dir: str, normal_dir: str):
    logger.info("Starting condition evaluation...")
    
    fall_vids = glob.glob(os.path.join(falls_dir, "*.mp4")) + glob.glob(os.path.join(falls_dir, "*.avi"))
    norm_vids = glob.glob(os.path.join(normal_dir, "*.mp4")) + glob.glob(os.path.join(normal_dir, "*.avi"))
    
    true_positives = 0
    false_negatives = 0
    false_positives = 0
    total_norm_hrs = 0.0
    
    logger.info(f"Evaluating {len(fall_vids)} fall clips...")
    for vid in fall_vids:
        res = evaluate_video(vid)
        if res.get("fall_detected"):
            true_positives += 1
        else:
            false_negatives += 1
            
    logger.info(f"Evaluating {len(norm_vids)} normal clips...")
    for vid in norm_vids:
        res = evaluate_video(vid)
        total_norm_hrs += res.get("duration_hrs", 0)
        if res.get("fall_detected"):
            false_positives += 1
            
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    faph = false_positives / total_norm_hrs if total_norm_hrs > 0 else 0.0
    
    logger.info("=== EVALUATION RESULTS ===")
    logger.info(f"Precision: {precision:.2f}")
    logger.info(f"Recall:    {recall:.2f}")
    logger.info(f"False Alerts Per Hour (FAPH): {faph:.2f} on normal footage")
    logger.info("==========================")
    
    return {
        "precision": precision,
        "recall": recall,
        "faph": faph
    }
