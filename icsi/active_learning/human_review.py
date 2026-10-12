import os
import cv2
import numpy as np
from typing import List

def queue_for_review(image: np.ndarray, detections: List[dict], output_dir: str, low_conf: float = 0.5, high_conf: float = 0.85) -> bool:
    """
    Queues frames containing uncertain detections for manual human review via CVAT/LabelStudio.
    The lower bound of 0.5 is deliberate: detections below this are predominantly background noise 
    and not worth a human annotator's time, whereas [0.5, 0.85] represents the critical learning boundary.
    """
    if not detections:
        return False
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if ANY detection falls in the uncertainty band
    needs_review = any(low_conf <= det.get("confidence", 0) < high_conf for det in detections)
    
    if needs_review:
        img_id = f"review_{len(os.listdir(output_dir))}.jpg"
        img_path = os.path.join(output_dir, img_id)
        cv2.imwrite(img_path, image)
        return True
        
    return False
