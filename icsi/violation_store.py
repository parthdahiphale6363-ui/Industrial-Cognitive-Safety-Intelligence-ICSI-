"""Persistent violation storage with JSON backend."""
import json
import os
import time
import uuid
from typing import List, Dict, Any, Optional
from threading import Lock

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
VIOLATIONS_FILE = os.path.join(DATA_DIR, "violations.json")

_lock = Lock()


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(VIOLATIONS_FILE):
        with open(VIOLATIONS_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)


def _load() -> List[Dict[str, Any]]:
    _ensure_data_dir()
    try:
        with open(VIOLATIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def _save(records: List[Dict[str, Any]]):
    _ensure_data_dir()
    with open(VIOLATIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def get_all(
    search: Optional[str] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    zone: Optional[str] = None,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    with _lock:
        records = _load()

    if search:
        q = search.lower()
        records = [
            r for r in records
            if q in r.get("subject", "").lower()
            or q in r.get("details", "").lower()
            or q in r.get("cam_zone", "").lower()
            or any(q in v.lower() for v in r.get("violations", []))
        ]
    if from_date:
        records = [r for r in records if r.get("date", "") >= from_date]
    if to_date:
        records = [r for r in records if r.get("date", "") <= to_date]
    if zone:
        records = [r for r in records if zone.lower() in r.get("cam_zone", "").lower()]

    return records[:limit]


def get_by_id(violation_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        for r in _load():
            if r.get("id") == violation_id:
                return r
    return None


def create(record: Dict[str, Any]) -> Dict[str, Any]:
    now = time.time()
    from datetime import datetime
    dt = datetime.now()

    entry = {
        "id": record.get("id") or str(uuid.uuid4()),
        "date": record.get("date") or dt.strftime("%Y-%m-%d"),
        "time": record.get("time") or dt.strftime("%H:%M:%S"),
        "cam_zone": record.get("cam_zone", "Live Camera"),
        "subject": record.get("subject", "Person"),
        "violations": record.get("violations", []),
        "details": record.get("details", ""),
        "confidence": record.get("confidence", "0%"),
        "image_src": record.get("image_src", ""),
        "risk_level": record.get("risk_level", "MEDIUM"),
        "osha_refs": record.get("osha_refs", []),
        "ai_remediation": record.get("ai_remediation", ""),
        "status": record.get("status", "OPEN"),
        "created_at": now,
    }

    with _lock:
        records = _load()
        records.insert(0, entry)
        _save(records)
    return entry


def update(violation_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with _lock:
        records = _load()
        for i, r in enumerate(records):
            if r.get("id") == violation_id:
                records[i] = {**r, **updates}
                _save(records)
                return records[i]
    return None


def delete(violation_id: str) -> bool:
    with _lock:
        records = _load()
        new_records = [r for r in records if r.get("id") != violation_id]
        if len(new_records) == len(records):
            return False
        _save(new_records)
        return True


def delete_all() -> int:
    with _lock:
        count = len(_load())
        _save([])
        return count


def get_stats() -> Dict[str, Any]:
    with _lock:
        records = _load()

    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    today_records = [r for r in records if r.get("date") == today]

    violation_types: Dict[str, int] = {}
    for r in records:
        for v in r.get("violations", []):
            violation_types[v] = violation_types.get(v, 0) + 1

    zones: Dict[str, int] = {}
    for r in records:
        z = r.get("cam_zone", "Unknown")
        zones[z] = zones.get(z, 0) + 1

    return {
        "total": len(records),
        "today": len(today_records),
        "open": sum(1 for r in records if r.get("status") == "OPEN"),
        "resolved": sum(1 for r in records if r.get("status") == "RESOLVED"),
        "violation_types": violation_types,
        "zones": zones,
    }
