import requests
import base64
import numpy as np
import cv2

# create a dummy image (e.g. gray 640x480)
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

try:
    res = requests.post("http://localhost:8000/api/detect-yolo", json=payload)
    print("Status:", res.status_code)
    print("Response:", res.json())
except Exception as e:
    print("Error:", e)
