"""
icsi/streams.py — Per-stream detection state.

Every source (the live camera, an uploaded video playing in the browser, each IP camera)
gets its own tracker, behaviour history and clock, so worker IDs, fall / sleep evidence
and motion measurements never mix between sources.

Clock
-----
Live streams use the wall clock. Recorded video passes its media time (seconds from the
start of the clip); the stream maps it onto a wall-clock base so that

* time-based rules (lying 3 s, sleeping 8 s, ...) measure *video* time, even when frames
  are analysed slower or faster than real time, and
* incident timestamps stay ordinary epoch seconds for storage and display.

A jump backwards (seek / replay) or forward by more than MAX_FORWARD_GAP_S restarts the
stream: tracks and behaviour history from another part of the video are not valid evidence.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional

from icsi.temporal_engine import TemporalEngine
from icsi.tracker import ByteTracker

MAX_FORWARD_GAP_S = 3.0
BACKWARD_TOLERANCE_S = 0.05
IDLE_EXPIRY_S = 15 * 60
MAX_STREAMS = 32


class StreamContext:
    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self.tracker = ByteTracker()
        self.temporal = TemporalEngine()
        self._base_wall: Optional[float] = None
        self._last_media_t: Optional[float] = None
        self.last_used = time.time()
        self.restarted = False  # True on the frame that restarted the stream

    def clock(self, media_t: Optional[float]) -> float:
        """Timestamp for this frame (epoch seconds). Restarts the stream on seeks."""
        self.last_used = time.time()
        self.restarted = False
        if media_t is None:
            return self.last_used
        media_t = float(media_t)
        last = self._last_media_t
        if self._base_wall is None or (
            last is not None
            and (media_t < last - BACKWARD_TOLERANCE_S or media_t - last > MAX_FORWARD_GAP_S)
        ):
            if self._base_wall is not None:
                self.reset()
                self.restarted = True
            self._base_wall = time.time() - media_t
        self._last_media_t = media_t
        return self._base_wall + media_t

    def reset(self) -> None:
        self.tracker.reset()
        self.temporal.reset()
        self._base_wall = None
        self._last_media_t = None


class StreamRegistry:
    def __init__(self):
        self._streams: Dict[str, StreamContext] = {}
        self._lock = threading.Lock()

    def get(self, stream_id: str) -> StreamContext:
        with self._lock:
            ctx = self._streams.get(stream_id)
            if ctx is None:
                self._expire_idle()
                ctx = StreamContext(stream_id)
                self._streams[stream_id] = ctx
            return ctx

    def reset(self, stream_id: Optional[str] = None) -> None:
        with self._lock:
            targets = [self._streams[stream_id]] if stream_id in self._streams else (
                list(self._streams.values()) if stream_id is None else []
            )
        for ctx in targets:
            ctx.reset()

    def ids(self):
        return list(self._streams)

    def _expire_idle(self) -> None:
        now = time.time()
        for sid in [s for s, c in self._streams.items() if now - c.last_used > IDLE_EXPIRY_S]:
            self._streams.pop(sid, None)
        while len(self._streams) >= MAX_STREAMS:
            oldest = min(self._streams.values(), key=lambda c: c.last_used)
            self._streams.pop(oldest.stream_id, None)


_registry: Optional[StreamRegistry] = None


def get_stream_registry() -> StreamRegistry:
    global _registry
    if _registry is None:
        _registry = StreamRegistry()
    return _registry
