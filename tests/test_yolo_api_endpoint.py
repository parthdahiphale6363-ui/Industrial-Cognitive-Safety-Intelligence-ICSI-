import unittest
import base64
import numpy as np
import cv2
from fastapi.testclient import TestClient
from icsi.api_gateway import app

class TestYOLOApiEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_detect_yolo_endpoint_structure(self):
        # Create a dummy image
        img = np.ones((480, 640, 3), dtype=np.uint8) * 128
        _, buffer = cv2.imencode('.jpg', img)
        b64 = base64.b64encode(buffer).decode('utf-8')

        payload = {
            "image": "data:image/jpeg;base64," + b64,
            "rules": {"hardhat": True, "vest": True, "mask": True, "glasses": False},
            "zone": "Live Camera",
            "frame_id": 1,
            "apply_clahe": True
        }

        res = self.client.post("/api/detect-yolo", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "SUCCESS")
        self.assertIn("workers", data)
        self.assertIsInstance(data["workers"], list)
        self.assertIn("summary", data)
        self.assertEqual(data["summary"]["total_persons"], len(data["workers"]))

if __name__ == "__main__":
    unittest.main()
