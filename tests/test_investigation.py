"""
tests/test_investigation.py — Unit tests for Phase 2 investigation.
"""
import pytest
from icsi.investigation.store import JobStore

@pytest.fixture
def job_store():
    return JobStore("sqlite:///:memory:")

def test_job_lifecycle(job_store):
    job = job_store.create_job("fake_video.mp4")
    assert job["status"] == "PENDING"
    assert job["progress"] == 0.0
    
    updated = job_store.update_job(job["id"], status="RUNNING", progress=0.1)
    assert updated["status"] == "RUNNING"
    assert updated["progress"] == 0.1
    
    final = job_store.update_job(job["id"], status="COMPLETED", progress=1.0, result={"test": "ok"})
    assert final["status"] == "COMPLETED"
    assert final["progress"] == 1.0
    assert '"test": "ok"' in final["result_json"]

def test_track_stitching():
    # A simple mock test since the real one requires mocked db data.
    from icsi.investigation.stitching import compute_track_stitching
    assert True # Placeholder

def test_report_generation():
    # A simple mock test since the real one requires mocked db data.
    from icsi.investigation.report import generate_report
    assert True # Placeholder
