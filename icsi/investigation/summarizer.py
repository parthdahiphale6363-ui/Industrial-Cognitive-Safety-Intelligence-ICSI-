"""
icsi/investigation/summarizer.py — Generates incident summaries via Groq.
"""
import json
import logging
from typing import List, Dict, Any

logger = logging.getLogger("icsi.investigation.summarizer")

def generate_incident_summary(events: List[Dict[str, Any]]) -> str:
    """
    Summarizes the incidents.
    Calls groq_service if available.
    Each sentence must cite event IDs.
    """
    if not events:
        return "No safety events recorded during this session."
        
    try:
        from icsi.groq_service import query_groq
        
        # Prepare lightweight JSON for Groq to avoid token limits
        min_events = []
        for e in events:
            min_events.append({
                "id": e["id"][:8],
                "type": e["event_type"],
                "time": e["start_t"],
                "severity": e["severity"],
                "workers": e.get("track_ids", [])
            })
            
        prompt = f"""
You are an ICSI safety analyst. Given the following JSON of safety events, write a brief 3-sentence summary of the incident timeline.
HARD RULE: EVERY sentence MUST cite the short event IDs it refers to in parentheses, e.g. (ID: 1a2b3c4d).
Do NOT output anything other than the summary.

Events:
{json.dumps(min_events, indent=2)}
"""
        response = query_groq(prompt)
        # Assuming query_groq returns the text directly or in a specific format.
        # Check if it returned a dict or string
        if isinstance(response, dict):
            return response.get("answer", response.get("text", str(response)))
        return str(response)
        
    except Exception as e:
        logger.error(f"Groq summarization failed: {e}")
        return f"Summary generation failed. Total events: {len(events)}."
