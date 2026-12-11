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

@mock.patch("icsi.investigation.worker.run_investigation_job")
def test_process_video_endpoint_queues_job(mock_job, tmp_path, monkeypatch):
    """
    /api/process_video validates the path, creates an investigation job and
    schedules run_investigation_job for it in the background.
    """
    monkeypatch.setenv("ICSI_VIDEO_DIRS", str(tmp_path))
    dummy_vid = tmp_path / "test.mp4"
    dummy_vid.write_bytes(b"fake video data")

    response = client.post("/api/process_video", params={"path": str(dummy_vid)})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "STARTED"
    assert body["job_id"]
    mock_job.assert_called_once_with(body["job_id"])

    # Missing file inside an allowed directory -> 404
    response_missing = client.post("/api/process_video", params={"path": str(tmp_path / "nope.mp4")})
    assert response_missing.status_code == 404


def test_process_video_rejects_paths_outside_allowed_dirs(tmp_path):
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"x")
    assert client.post("/api/process_video", params={"path": str(outside)}).status_code == 400
    assert client.post("/api/process_video", params={"path": "../../../etc/passwd"}).status_code == 400


@mock.patch("icsi.investigation.worker.run_investigation_job")
def test_process_video_upload_filename_is_sanitized(mock_job, tmp_path, monkeypatch):
    import icsi.api_gateway as gw
    monkeypatch.setattr(gw, "UPLOAD_DIR", str(tmp_path))
    files = {"file": ("../../evil name.mp4", b"data", "video/mp4")}
    response = client.post("/api/process_video", files=files)
    assert response.status_code == 200
    saved = response.json()["path"]
    assert saved.startswith(str(tmp_path))
    assert ".." not in saved.replace(str(tmp_path), "")

    bad = client.post("/api/process_video", files={"file": ("payload.exe", b"x", "application/octet-stream")})
    assert bad.status_code == 400


def test_delete_violations_requires_admin_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token-123456")
    assert client.delete("/api/violations").status_code == 401
    assert client.delete("/api/violations", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.delete("/api/violations/does-not-exist").status_code == 401
    ok = client.delete("/api/violations/does-not-exist", headers={"X-Admin-Token": "test-admin-token-123456"})
    assert ok.status_code == 404  # authorized, record simply does not exist


def test_proxy_stream_blocks_internal_targets():
    for url in (
        "http://127.0.0.1:8000/health",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://example.com/x",
    ):
        assert client.get("/api/proxy-stream", params={"url": url}).status_code == 400, url


def test_proxy_stream_host_allowlist(monkeypatch):
    monkeypatch.setenv("ICSI_STREAM_ALLOWED_HOSTS", "camera1.site.local")
    resp = client.get("/api/proxy-stream", params={"url": "http://192.168.1.50/video"})
    assert resp.status_code == 400


def test_investigate_unknown_incident_returns_404():
    resp = client.post("/api/emergencies/INC-DOES-NOT-EXIST-W-001-FALL/investigate")
    assert resp.status_code == 404
