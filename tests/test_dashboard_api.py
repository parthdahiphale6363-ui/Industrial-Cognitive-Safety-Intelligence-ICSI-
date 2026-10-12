from fastapi.testclient import TestClient
from icsi.api_gateway import app
import unittest.mock as mock

client = TestClient(app)

def test_feature_flags_endpoint():
    """
    Test API Wiring Only: Verifies that the /api/features endpoint
    successfully parses and returns the JSON structure of feature_flags.json.
    """
    response = client.get("/api/features")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    # Check if at least one expected flag exists (from earlier phases)
    assert "phase1_events" in data

@mock.patch("icsi.api_gateway.run_video")
def test_process_video_endpoint(mock_run_video, tmp_path):
    """
    Test API Wiring Only: Verifies that the /api/process_video endpoint
    correctly validates local file existence and successfully passes the 
    path to the YOLO detector entry point.
    
    WARNING: This test DOES NOT validate the correctness of the video 
    processing pipeline itself. It strictly validates the API plumbing.
    """
    # Create a dummy video file
    dummy_vid = tmp_path / "test.mp4"
    dummy_vid.write_text("fake video data")
    
    # Test valid path
    response = client.post(f"/api/process_video?path={dummy_vid}")
    assert response.status_code == 200
    assert response.json()["status"] == "SUCCESS"
    mock_run_video.assert_called_once_with(str(dummy_vid), show=False)
    
    # Test invalid path
    response_invalid = client.post("/api/process_video?path=/path/does/not/exist.mp4")
    assert response_invalid.status_code == 404
