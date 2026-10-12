import os
import cv2
import numpy as np
from icsi.active_learning.pseudo_label import generate_pseudo_labels
from icsi.active_learning.human_review import queue_for_review
from training.registry import promote_model, rollback, get_active_model_path

def test_pseudo_label_threshold(tmp_path):
    output_dir = str(tmp_path / "pseudo")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Mix of high and slightly lower confidence
    detections_mixed = [
        {"class_id": 0, "confidence": 0.86, "bbox": [0.5, 0.5, 0.1, 0.1]},
        {"class_id": 0, "confidence": 0.84, "bbox": [0.2, 0.2, 0.1, 0.1]}
    ]
    
    # Because one detection is 0.84 (below 0.85 threshold), it should NOT generate labels
    assert not generate_pseudo_labels(img, detections_mixed, output_dir, conf_thresh=0.85)
    
    # All high confidence
    detections_high = [
        {"class_id": 0, "confidence": 0.86, "bbox": [0.5, 0.5, 0.1, 0.1]},
        {"class_id": 0, "confidence": 0.90, "bbox": [0.2, 0.2, 0.1, 0.1]}
    ]
    assert generate_pseudo_labels(img, detections_high, output_dir, conf_thresh=0.85)
    
    assert os.path.exists(os.path.join(output_dir, "images", "pseudo_0.jpg"))
    assert os.path.exists(os.path.join(output_dir, "labels", "pseudo_0.txt"))

def test_human_review_queue(tmp_path):
    output_dir = str(tmp_path / "review")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Detection exactly in the 0.5 - 0.85 band
    det_review = [{"class_id": 0, "confidence": 0.60, "bbox": [0.5, 0.5, 0.1, 0.1]}]
    assert queue_for_review(img, det_review, output_dir)
    assert len(os.listdir(output_dir)) == 1
    
    # Detection too high (handled by pseudo-labeling)
    det_high = [{"class_id": 0, "confidence": 0.90, "bbox": [0.5, 0.5, 0.1, 0.1]}]
    assert not queue_for_review(img, det_high, output_dir)
    
    # Detection too low (noise)
    det_noise = [{"class_id": 0, "confidence": 0.40, "bbox": [0.5, 0.5, 0.1, 0.1]}]
    assert not queue_for_review(img, det_noise, output_dir)

def test_registry_targeted_rollback(tmp_path):
    mock_registry = str(tmp_path / "mock_registry.json")
    
    # Create 3 mock versions
    promote_model("v1_weights.pt", 0.70, "v1", custom_path=mock_registry)
    promote_model("v2_weights.pt", 0.75, "v2", custom_path=mock_registry)
    promote_model("v3_weights.pt", 0.80, "v3", custom_path=mock_registry)
    
    assert get_active_model_path(custom_path=mock_registry) == "v3_weights.pt"
    
    # Rollback explicitly to v1.0
    # Note: version_id in registry is v1.0, v2.0, v3.0 based on len()
    assert rollback(target_version="v1.0", custom_path=mock_registry)
    
    assert get_active_model_path(custom_path=mock_registry) == "v1_weights.pt"
