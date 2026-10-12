import os
import cv2
import numpy as np
from typing import List

def generate_pseudo_labels(image: np.ndarray, detections: List[dict], output_dir: str, conf_thresh: float = 0.85) -> bool:
    """
    Given a list of YOLO-format detections, generates a pseudo-label text file
    if ALL detections exceed the confidence threshold (to ensure high precision).
    """
    if not detections:
        return False
        
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
    
    # We only pseudo-label if every detection in the frame is high confidence.
    # This prevents bounding box omissions from becoming false-negatives during training.
    if any(det.get("confidence", 0) < conf_thresh for det in detections):
        return False
        
    img_id = f"pseudo_{len(os.listdir(os.path.join(output_dir, 'images')))}"
    img_path = os.path.join(output_dir, "images", f"{img_id}.jpg")
    lbl_path = os.path.join(output_dir, "labels", f"{img_id}.txt")
    
    cv2.imwrite(img_path, image)
    
    with open(lbl_path, "w") as f:
        for det in detections:
            # Format: class_id center_x center_y width height
            cls_id = det.get("class_id", 0)
            bbox = det.get("bbox", [0, 0, 0, 0])  # Assuming normalized cx, cy, w, h
            f.write(f"{cls_id} {bbox[0]:.4f} {bbox[1]:.4f} {bbox[2]:.4f} {bbox[3]:.4f}\n")
            
    return True
