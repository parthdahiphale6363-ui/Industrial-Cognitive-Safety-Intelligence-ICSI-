import unittest
import numpy as np
from icsi.yolo_detector import YOLODetector
from icsi.tracker import ByteTracker, Track, KalmanFilter

class TestPersonCountAndDeduplication(unittest.TestCase):
    def setUp(self):
        self.detector = YOLODetector()
        self.tracker = ByteTracker()

    def test_filter_duplicate_persons(self):
        # Create 3 person bounding boxes: 2 heavily overlapping (duplicate), 1 distinct
        persons = [
            {"class": "person", "confidence": 0.85, "bbox": [100.0, 100.0, 200.0, 400.0]},
            {"class": "person", "confidence": 0.70, "bbox": [105.0, 102.0, 202.0, 403.0]}, # High IoU overlap with first
            {"class": "person", "confidence": 0.90, "bbox": [400.0, 100.0, 500.0, 400.0]}, # Distinct person
        ]

        filtered = self.detector._filter_duplicate_persons(persons, iou_thresh=0.45)
        self.assertEqual(len(filtered), 2, f"Expected 2 persons after NMS deduplication, got {len(filtered)}")
        confidences = [p["confidence"] for p in filtered]
        self.assertIn(0.85, confidences)
        self.assertIn(0.90, confidences)
        self.assertNotIn(0.70, confidences)

    def test_tracker_deduplication_and_count(self):
        self.tracker.reset()
        # Frame 1: 2 distinct persons
        workers_f1 = [
            {"bbox": [50.0, 50.0, 100.0, 200.0], "confidence": 0.8, "compliant": True, "missing_ppe": []},
            {"bbox": [300.0, 50.0, 350.0, 200.0], "confidence": 0.85, "compliant": True, "missing_ppe": []},
        ]
        tracked_f1 = self.tracker.update(workers_f1)
        self.assertEqual(len(tracked_f1), 2)

        # Frame 2: duplicate bounding box introduced for first person
        workers_f2 = [
            {"bbox": [50.0, 50.0, 100.0, 200.0], "confidence": 0.8, "compliant": True, "missing_ppe": []},
            {"bbox": [52.0, 51.0, 101.0, 201.0], "confidence": 0.75, "compliant": True, "missing_ppe": []},
            {"bbox": [300.0, 50.0, 350.0, 200.0], "confidence": 0.85, "compliant": True, "missing_ppe": []},
        ]
        tracked_f2 = self.tracker.update(workers_f2)
        self.assertEqual(len(tracked_f2), 2, f"Expected 2 tracked workers after track deduplication, got {len(tracked_f2)}")

if __name__ == "__main__":
    unittest.main()
