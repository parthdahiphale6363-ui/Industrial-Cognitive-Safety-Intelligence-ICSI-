"""
icsi/condition/pose.py — Pose estimation using YOLOv8-pose.
"""
import logging
from typing import Any, Dict, List
import os

from icsi.inference_device import predict_kwargs

logger = logging.getLogger("icsi.condition.pose")

def _compute_iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

class PoseAnalyzer:
    def __init__(self):
        try:
            from ultralytics import YOLO
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "models", "yolov8n-pose.pt"
            )
            # YOLO will auto-download if it doesn't exist.
            self.model = YOLO(model_path)
            logger.info("Pose model loaded successfully.")
        except ImportError:
            logger.error("Ultralytics not installed. PoseAnalyzer disabled.")
            self.model = None

    def analyze_poses(self, frame: Any, tracked_workers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Runs YOLOv8-pose on the frame and attaches keypoints to tracked workers via IoU.
        """
        if self.model is None or not tracked_workers:
            return tracked_workers

        results = self.model(frame, verbose=False, **predict_kwargs())
        
        # Parse pose results
        # A result contains boxes and keypoints.
        detected_poses = []
        for r in results:
            if r.keypoints is None or r.boxes is None:
                continue
                
            kpts_xy = r.keypoints.xy.cpu().numpy() # (N, 17, 2)
            kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
            boxes = r.boxes.xyxy.cpu().numpy() # (N, 4)
            
            for i in range(len(boxes)):
                box = boxes[i]
                pts = kpts_xy[i]
                conf = kpts_conf[i] if kpts_conf is not None else [1.0]*17
                
                # YOLOv8 keypoint format:
                # 0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear
                # 5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow
                # 9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip
                # 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
                
                detected_poses.append({
                    "pose_box": box.tolist(),
                    "keypoints": pts.tolist(),
                    "keypoints_conf": conf.tolist()
                })

        # Match to tracked workers
        for worker in tracked_workers:
            bbox = worker.get("bbox") # [x1, y1, x2, y2]
            if not bbox:
                continue
                
            best_iou = 0.0
            best_pose = None
            
            for pose in detected_poses:
                iou = _compute_iou(bbox, pose["pose_box"])
                if iou > 0.3 and iou > best_iou:
                    best_iou = iou
                    best_pose = pose
                    
            if best_pose:
                worker["keypoints"] = best_pose["keypoints"]
                worker["keypoints_conf"] = best_pose["keypoints_conf"]

        return tracked_workers
