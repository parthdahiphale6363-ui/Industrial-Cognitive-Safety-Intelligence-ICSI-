"""
End-to-end video investigation on the bundled 'fallen worker' clip (overhead view of a
worker on the floor with a rescuer kneeling beside them).

Runs against the isolated test data dir (tests/conftest.py) and checks only this run's video.
"""
import asyncio
import os

from icsi.events.store import get_event_store
from icsi.investigation.store import get_job_store
from icsi.investigation.worker import run_investigation_job

CLIP = "fallen worker.mp4"


def test_fallen_worker_investigation_reports_a_fall():
    job_store = get_job_store()
    job = job_store.create_job(os.path.abspath(os.path.join("tests", "data", CLIP)))
    asyncio.run(run_investigation_job(job["id"], max_fps=25.0))

    done = job_store.get_job(job["id"])
    assert done["status"] == "COMPLETED", done.get("error")

    store = get_event_store()
    video = store.find_latest_video(CLIP)
    assert video is not None
    events = store.query_events(video_id=video["id"], limit=None)
    falls = [e for e in events if e.get("event_type") == "WORKER_FALL"]
    assert falls, f"No WORKER_FALL for {CLIP}; got {[e.get('event_type') for e in events]}"

    # Scene frames carry the condition pose, so DSL rules can be backtested on this clip.
    import json
    poses = {
        ent.get("pose")
        for f in store.get_scene_frames(video["id"])
        for ent in json.loads(f["entities_json"])
    }
    assert "fallen" in poses
