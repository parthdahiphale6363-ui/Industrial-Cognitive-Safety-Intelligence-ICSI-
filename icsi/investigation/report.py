"""
icsi/investigation/report.py — Aggregates stats into a worker-wise report.
"""
from typing import Any, Dict
from icsi.events.store import get_event_store
from icsi.investigation.summarizer import generate_incident_summary

def generate_report(video_id: str, stitching_map: Dict[str, str]) -> Dict[str, Any]:
    store = get_event_store()
    
    # 1. Fetch all events for this video
    events = store.query_events(video_id=video_id, limit=None)
    
    # 2. Re-map track IDs in events using stitching_map
    # We do NOT mutate the DB to preserve hashes, we only mutate the report view.
    for ev in events:
        mapped_ids = list(set([stitching_map.get(t, t) for t in ev.get("track_ids", [])]))
        ev["track_ids"] = mapped_ids

    # 3. Worker-wise stats
    worker_stats: Dict[str, Dict[str, Any]] = {}
    
    # Need track duration. Fetch all tracks.
    with store._session() as s:
        from icsi.events.models import Track
        from sqlalchemy import select
        tracks = s.execute(select(Track).where(Track.video_id == video_id)).scalars().all()
        
    for t in tracks:
        tid = stitching_map.get(t.track_label, t.track_label)
        if tid not in worker_stats:
            worker_stats[tid] = {
                "worker_id": tid,
                "time_observed_s": 0.0,
                "highest_risk": "LOW",
                "violations_count": 0,
                "violation_types": set(),
                "ppe_violation_s": 0.0,
            }
        duration = t.last_seen_t - t.first_seen_t
        worker_stats[tid]["time_observed_s"] += duration
        
    for ev in events:
        for tid in ev.get("track_ids", []):
            if tid in worker_stats:
                worker_stats[tid]["violations_count"] += 1
                worker_stats[tid]["violation_types"].add(ev["event_type"])
                if ev["event_type"] == "PPE_VIOLATION" and ev.get("end_t") is not None:
                    worker_stats[tid]["ppe_violation_s"] += max(0.0, ev["end_t"] - ev["start_t"])
                
                # Upgrade risk
                risk_levels = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
                curr_risk = worker_stats[tid]["highest_risk"]
                ev_risk = ev.get("severity", "LOW")
                if risk_levels.get(ev_risk, 0) > risk_levels.get(curr_risk, 0):
                    worker_stats[tid]["highest_risk"] = ev_risk

    # Convert sets to list
    for w in worker_stats.values():
        w["violation_types"] = list(w["violation_types"])
        # PPE compliance = share of observed time without an open PPE violation episode.
        observed = w["time_observed_s"]
        violated = min(w.pop("ppe_violation_s"), observed) if observed > 0 else 0.0
        if observed > 0:
            w["compliance_pct"] = round(100.0 * (1.0 - violated / observed), 1)
        else:
            w["compliance_pct"] = 0.0 if "PPE_VIOLATION" in w["violation_types"] else 100.0
        w["ppe_violation_s"] = round(violated, 1)
        w["time_observed_s"] = round(observed, 1)

    # 4. Site summary
    total_violations = len(events)
    violation_counts = {}
    for ev in events:
        v_type = ev["event_type"]
        violation_counts[v_type] = violation_counts.get(v_type, 0) + 1
        
    most_frequent = max(violation_counts, key=violation_counts.get) if violation_counts else "None"
    
    # 5. Narrative summary via Groq
    narrative = generate_incident_summary(events)
    
    return {
        "video_id": video_id,
        "site_summary": {
            "total_violations": total_violations,
            "most_frequent_violation": most_frequent,
            "narrative_summary": narrative
        },
        "worker_report": list(worker_stats.values()),
        "event_timeline": [
            {
                "time": ev["start_t"],
                "type": ev["event_type"],
                "severity": ev["severity"],
                "workers": ev["track_ids"]
            }
            for ev in sorted(events, key=lambda x: x["start_t"])
        ]
    }
