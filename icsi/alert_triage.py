import json
import os
import asyncio
import time
from typing import List, Dict, Any, Optional

CONFIG_PATH = os.path.join(os.path.dirname(__file__), 'config.json')

def load_keywords() -> List[str]:
    try:
        with open(CONFIG_PATH, 'r') as f:
            data = json.load(f)
            return data.get('distress_keywords', [])
    except Exception:
        return ["help", "fire", "emergency"]

KEYWORDS = load_keywords()

def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def match_distress_keywords(transcript: str) -> bool:
    """Pre-filter scanning transcript for distress terms with fuzzy matching."""
    if not transcript:
        return False
        
    transcript_lower = transcript.lower()
    words = transcript_lower.split()
    
    for keyword in KEYWORDS:
        keyword_lower = keyword.lower()
        # Direct substring match
        if keyword_lower in transcript_lower:
            return True
            
        # Fuzzy match for single-word keywords
        if " " not in keyword_lower:
            for w in words:
                # Remove punctuation from word
                w_clean = ''.join(e for e in w if e.isalnum())
                if len(w_clean) > 3 and levenshtein_distance(w_clean, keyword_lower) <= 1:
                    return True
                    
    return False

# ==================== ALERT TRIAGE LAYER ====================
import heapq
import uuid
import itertools

_triage_lock = asyncio.Lock()
_zone_cooldowns: Dict[str, float] = {}
_alert_queue = [] # Priority queue of (priority, timestamp, counter, alert_dict)
_tiebreaker = itertools.count()
COOLDOWN_SECONDS = 30.0

async def triage_alert(zone: str, alert_data: Dict[str, Any]) -> bool:
    """
    Evaluates an alert for a specific zone.
    Returns True if the alert was queued, False if it was dropped due to cooldown.
    """
    now = time.time()
    
    async with _triage_lock:
        last_alert_time = _zone_cooldowns.get(zone, 0.0)
        
        # Check cooldown
        if now - last_alert_time < COOLDOWN_SECONDS:
            return False
            
        # Update cooldown immediately under the same lock
        _zone_cooldowns[zone] = now
        
        # Priority mapping: lower number = higher priority
        urgency = alert_data.get("urgency", 1)
        priority = 5 - urgency # 5 urgency -> 0 priority
        
        alert_item = {
            "id": str(uuid.uuid4()),
            "zone": zone,
            "timestamp": now,
            "status": "Open",
            "data": alert_data
        }
        
        heapq.heappush(_alert_queue, (priority, now, next(_tiebreaker), alert_item))
        return True

async def get_active_alerts() -> List[Dict[str, Any]]:
    """Returns a list of active alerts, highest urgency first."""
    async with _triage_lock:
        return [item[3] for item in sorted(_alert_queue)]
        
async def update_alert_status(alert_id: str, new_status: str) -> bool:
    """Update the status of an alert (Open -> Acknowledged -> Resolved)."""
    async with _triage_lock:
        for i, (p, ts, tb, alert) in enumerate(_alert_queue):
            if alert["id"] == alert_id:
                alert["status"] = new_status
                if new_status == "Resolved":
                    _alert_queue.pop(i)
                    heapq.heapify(_alert_queue)
                return True
        return False

