"""
icsi/investigation/worker.py — Background processor for video investigation.
"""
import asyncio
import logging
import os
import time

from icsi.investigation.store import get_job_store
from icsi.investigation.stitching import compute_track_stitching
from icsi.events.store import get_event_store
from icsi.events.scene_export import build_scene_frame, detect_violations_from_workers
from icsi.yolo_detector import get_detector
from icsi.tracker import get_tracker
from icsi.investigation.report import generate_report

from icsi.condition.pose import PoseAnalyzer
from icsi.condition.state_machine import ConditionStateMachine
from icsi.condition.alerts import process_condition_alerts

logger = logging.getLogger("icsi.investigation.worker")

def _open_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None

async def run_investigation_job(job_id: str, max_fps: float = 5.0) -> None:
    job_store = get_job_store()
    event_store = get_event_store()
    job = job_store.get_job(job_id)
    if not job:
        logger.error(f"Job {job_id} not found.")
        return
        
    video_path = job["video_path"]
    if not os.path.exists(video_path):
        job_store.update_job(job_id, status="FAILED", error="Video file not found.")
        return

    job_store.update_job(job_id, status="RUNNING")
    
    cv2 = _open_cv2()
    if cv2 is None:
        job_store.update_job(job_id, status="FAILED", error="OpenCV not available.")
        return
        
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_stride = max(1, int(src_fps / max_fps))
    
    detector = get_detector()
    tracker = get_tracker()
    tracker.reset()
    
    pose_analyzer = PoseAnalyzer()
    state_machine = ConditionStateMachine(fps=(src_fps / frame_stride))
    
    # Register video in events DB
    video_record = event_store.create_video({"filename": os.path.basename(video_path), "fps": src_fps})
    video_id = video_record["id"]
    
    frame_idx = 0
    processed_count = 0
    alert_tasks = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue
                
            timestamp_s = frame_idx / src_fps
            
            # 1. Detect
            analysis = detector.analyze_workers(frame, rules={"hardhat": True, "vest": True, "mask": False, "glasses": False}, apply_clahe=True)
            workers = analysis.get("workers", [])
            
            # 2. Track
            tracked_workers = tracker.update(workers)
            
            # 3. Pose & Condition
            tracked_workers = pose_analyzer.analyze_poses(frame, tracked_workers)
            state_machine.update(tracked_workers, timestamp_s)
            new_alerts = list(state_machine.get_alerts())
            if new_alerts:
                # Add to alert_tasks to await later
                alert_tasks.append(asyncio.create_task(process_condition_alerts(new_alerts, video_id)))
            
            # 4. Ingest scene frame & violations
            scene_frame = build_scene_frame(tracked_workers, timestamp_s, video_id, frame_idx)
            event_store.ingest_frame(scene_frame)
            
            violation_specs = detect_violations_from_workers(tracked_workers, timestamp_s, video_id, "Video Upload")
            for spec in violation_specs:
                event_store.create_event(spec)
                
            # 5. Upsert tracks
            for w in tracked_workers:
                event_store.upsert_track({
                    "track_label": w.get("worker_id"),
                    "video_id": video_id,
                    "last_seen_t": timestamp_s,
                    "first_seen_t": timestamp_s # store upsert_track handles this
                })
                
            frame_idx += 1
            processed_count += 1
            
            if processed_count % 10 == 0:
                progress = min(0.90, frame_idx / total_frames) if total_frames > 0 else 0.5
                job_store.update_job(job_id, progress=progress)
                await asyncio.sleep(0) # yield to event loop
                
        # 6. Track Stitching
        job_store.update_job(job_id, progress=0.92)
        stitching_map = compute_track_stitching(video_id)
        
        # 7. Generate Report
        job_store.update_job(job_id, progress=0.95)
        report_data = generate_report(video_id, stitching_map)
        
        # 8. Wait for alert tasks to finish
        if alert_tasks:
            await asyncio.gather(*alert_tasks, return_exceptions=True)
        
        job_store.update_job(job_id, status="COMPLETED", progress=1.0, result=report_data)
        
    except Exception as e:
        logger.exception(f"Job {job_id} failed.")
        job_store.update_job(job_id, status="FAILED", error=str(e))
    finally:
        cap.release()
