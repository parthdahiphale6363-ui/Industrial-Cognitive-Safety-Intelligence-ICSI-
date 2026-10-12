import sys
import os
import time

# Ensure imports work when run standalone
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from icsi.api_gateway import app
from icsi.groq_service import text_to_speech
from icsi import alert_triage

client = TestClient(app)

def synthesize_clip(text: str) -> bytes:
    print(f"Synthesizing audio for: '{text}'")
    result = text_to_speech(text)
    if result.get("status") == "SUCCESS":
        return result["audio"]
    else:
        raise Exception(f"TTS failed: {result}")

def main():
    clip1_text = "help me, my leg is stuck in the machine!"
    clip2_text = "watch out, the fire exit sign is blocked."
    clip3_text = "I'm just going to move this box over here."
    
    clip1_audio = synthesize_clip(clip1_text)
    clip2_audio = synthesize_clip(clip2_text)
    clip3_audio = synthesize_clip(clip3_text)
    
    print("\n--- Testing Clip 1 (Distress) ---")
    resp1 = client.post("/api/audio-distress", data={"zone": "Zone_Test_1"}, files={"audio": ("clip1.mp3", clip1_audio, "audio/mpeg")})
    data1 = resp1.json()
    print("Transcript:", data1.get("transcript"))
    print("Keyword matched:", data1.get("message") != "No distress keywords found")
    print("LLM Output:", data1.get("data"))
    print("Alert created (distress):", data1.get("distress"))
    print("Alert queued in triage:", data1.get("queued"))
    assert data1.get("distress") is True
    
    print("\n--- Testing Clip 2 (False Positive) ---")
    resp2 = client.post("/api/audio-distress", data={"zone": "Zone_Test_2"}, files={"audio": ("clip2.mp3", clip2_audio, "audio/mpeg")})
    data2 = resp2.json()
    print("Transcript:", data2.get("transcript"))
    print("Keyword matched:", data2.get("message") != "No distress keywords found")
    print("LLM Output:", data2.get("data"))
    print("Alert created:", data2.get("distress"))
    assert data2.get("distress") is False
    
    print("\n--- Testing Clip 3 (No Keywords) ---")
    resp3 = client.post("/api/audio-distress", data={"zone": "Zone_Test_3"}, files={"audio": ("clip3.mp3", clip3_audio, "audio/mpeg")})
    data3 = resp3.json()
    print("Transcript:", data3.get("transcript"))
    print("Keyword matched:", data3.get("message") != "No distress keywords found")
    print("LLM Output:", data3.get("data"))
    print("Alert created:", data3.get("distress", False))
    assert data3.get("message") == "No distress keywords found"
    
    print("\n--- Testing Clip 1 Cooldown Check ---")
    # Send clip 1 again to the SAME zone immediately
    resp4 = client.post("/api/audio-distress", data={"zone": "Zone_Test_1"}, files={"audio": ("clip1.mp3", clip1_audio, "audio/mpeg")})
    data4 = resp4.json()
    print("Transcript:", data4.get("transcript"))
    print("LLM Output:", data4.get("data"))
    print("Alert created (distress flag):", data4.get("distress"))
    print("Alert queued in triage:", data4.get("queued"))
    assert data4.get("distress") is True
    assert data4.get("queued") is False
    
    print("\nAll pipeline tests passed successfully!")

if __name__ == "__main__":
    main()
