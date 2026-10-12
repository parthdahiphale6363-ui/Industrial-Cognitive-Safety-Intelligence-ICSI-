import os, asyncio, json
from dotenv import load_dotenv
load_dotenv()
from icsi.investigation.worker import run_investigation_job
from icsi.investigation.store import get_job_store
from icsi.events.store import get_event_store
from icsi.investigator.agent import InvestigatorAgent, Verifier

async def main():
    job_store = get_job_store()
    agent = InvestigatorAgent()
    verifier = Verifier()

    videos = [
        "fallen worker.mp4",
        "fast_fall_test.mp4",
        "injured worker.mp4",
        "No helmet weared worker.mp4"
    ]
    
    gt_path = os.path.join("tests", "data", "incidents_gt.json")
    with open(gt_path, "r") as f:
        data = json.load(f)

    for inc in data["incidents"]:
        vid_name = inc["video_file"]
        video_abs_path = os.path.abspath(f"tests/data/{vid_name}")
        
        import icsi.events.store
        if hasattr(icsi.events.store, '_store_instance') and icsi.events.store._store_instance:
            icsi.events.store._store_instance._engine.dispose()
            icsi.events.store._store_instance = None
            
        # Clear the event store DB
        db_path = "data/generate_reports_db.db"
        if os.path.exists(db_path):
            os.remove(db_path)
            print("Deleted old event store DB")
        
        icsi.events.store._DEFAULT_DB_URL = f"sqlite:///{db_path}"
        event_store = get_event_store()
        
        job = job_store.create_job(video_abs_path)
        await run_investigation_job(job["id"], max_fps=25.0)
        
        events = event_store.query_events()
            
        target_event = None
        if vid_name == "No helmet weared worker.mp4":
            target_event = next((e for e in events if e.get("event_type") == "PPE_VIOLATION" or e.get("type") == "PPE_VIOLATION"), None)
        else:
            target_event = next((e for e in events if e.get("event_type") == "WORKER_FALL" or e.get("type") == "WORKER_FALL"), None)
            
        if not target_event:
            print(f"Skipping {vid_name}, no target event found!")
            continue
            
        event_id = target_event["id"]
        inc["event_id"] = event_id
        
        print(f"Running agent for {vid_name} (Event: {event_id})")
        prompt = (
            f"Investigate the incident with event ID {event_id} from {vid_name}. "
            f"Only use the facts provided in the event data. DO NOT invent or hallucinate details like floor conditions, "
            f"procurement policies, or worker interviews if they are not present in the event data. "
            f"If the root cause cannot be fully determined from the data alone, state that it is unknown or requires further physical investigation. "
            f"Cite the event ID exactly like this: [{event_id}] when referring to facts from the event."
        )
        result = agent.run_investigation(prompt)
        report = result.get("report", "")
        print(f"RAW REPORT for {vid_name}:\n{report}\n")
        verified = verifier.verify_report(report, [event_id])
        
        inc["description"] = verified
        print(f"Done for {vid_name}")
        
    with open(gt_path, "w") as f:
        json.dump(data, f, indent=4)
        
if __name__ == "__main__":
    asyncio.run(main())
