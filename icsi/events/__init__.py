# icsi/events/__init__.py
"""
ICSI Event Foundation package (Phase 1).

Public re-exports so callers can do:
    from icsi.events import EventStore, get_event_store
"""
from icsi.events.store import EventStore, get_event_store

__all__ = ["EventStore", "get_event_store"]
