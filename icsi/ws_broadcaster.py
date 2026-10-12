"""
icsi/ws_broadcaster.py — WebSocket Event Broadcaster for ICSI Platform.

Manages a set of connected WebSocket clients and pushes live structured
event payloads (emergencies, worker risk scores, anomaly bursts) to all
connected dashboard sessions in real-time.

FastAPI usage::

    from icsi.ws_broadcaster import broadcaster, ws_endpoint

    app.add_api_websocket_route("/ws/events", ws_endpoint)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("icsi.ws_broadcaster")


class WebSocketBroadcaster:
    """Thread-safe WebSocket connection manager with broadcast support."""

    def __init__(self) -> None:
        self._connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections.add(ws)
        logger.info(f"WS client connected. Total: {len(self._connections)}")

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)
        logger.info(f"WS client disconnected. Total: {len(self._connections)}")

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        """Send a JSON payload to every connected client."""
        if not self._connections:
            return
        message = json.dumps(payload)
        dead: List[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self._connections)

    def broadcast_sync(self, payload: Dict[str, Any]) -> None:
        """
        Synchronous wrapper for broadcast — schedules broadcast on the
        running event loop (safe to call from sync FastAPI route handlers).
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(self.broadcast(payload))
            else:
                loop.run_until_complete(self.broadcast(payload))
        except RuntimeError:
            # No event loop in this thread — silently skip
            pass


# ─── Singleton broadcaster ───────────────────────────────────────────────────

broadcaster = WebSocketBroadcaster()


# ─── Event type builders ─────────────────────────────────────────────────────

def build_risk_update_event(workers: List[Dict[str, Any]], zone: str, frame_id: int) -> Dict[str, Any]:
    """Build a WS event payload for per-worker risk score updates."""
    return {
        "event":    "RISK_UPDATE",
        "ts":       time.time(),
        "zone":     zone,
        "frame_id": frame_id,
        "workers": [
            {
                "id":          w.get("id") or w.get("track_id"),
                "risk_score":  w.get("risk_score", 0),
                "risk_level":  w.get("risk_level", "SAFE"),
                "risk_breakdown": w.get("risk_breakdown", {}),
                "compliant":   w.get("compliant", True),
                "missing_ppe": w.get("missing_ppe", []),
                "bbox":        w.get("bbox", []),
                "emergency_type": w.get("emergency_type"),
                "safety_alert_type": w.get("safety_alert_type"),
            }
            for w in workers
        ],
        "summary": {
            "total":    len(workers),
            "critical": sum(1 for w in workers if w.get("risk_level") == "CRITICAL"),
            "high":     sum(1 for w in workers if w.get("risk_level") == "HIGH"),
            "medium":   sum(1 for w in workers if w.get("risk_level") == "MEDIUM"),
            "low":      sum(1 for w in workers if w.get("risk_level") == "LOW"),
            "safe":     sum(1 for w in workers if w.get("risk_level") == "SAFE"),
        }
    }


def build_emergency_event(incident: Dict[str, Any]) -> Dict[str, Any]:
    """Build a WS event payload for an emergency incident."""
    return {
        "event":       "EMERGENCY",
        "ts":          time.time(),
        "incident_id": incident.get("incident_id"),
        "worker_id":   incident.get("worker_id"),
        "type":        incident.get("type"),
        "severity":    incident.get("severity"),
        "zone":        incident.get("zone"),
        "description": incident.get("description"),
    }


def build_burst_event(zone: str, burst_info: Dict[str, Any]) -> Dict[str, Any]:
    """Build a WS event payload for an anomaly burst."""
    return {
        "event":       "ANOMALY_BURST",
        "ts":          time.time(),
        "zone":        zone,
        "is_burst":    burst_info.get("is_burst", False),
        "rate_per_min": burst_info.get("rate_per_min", 0),
        "baseline_per_min": burst_info.get("baseline_per_min", 0),
        "multiplier":  burst_info.get("multiplier", 0),
        "event_count": burst_info.get("event_count", 0),
    }


def build_alert_event(alert: Dict[str, Any]) -> Dict[str, Any]:
    """Build a WS event payload for a grouped safety alert."""
    return {
        "event":       "ALERT",
        "ts":          time.time(),
        "alert_id":    alert.get("alert_id"),
        "worker_id":   alert.get("worker_id"),
        "type":        alert.get("type"),
        "severity":    alert.get("severity"),
        "zone":        alert.get("zone"),
        "count":       alert.get("count", 1),
        "description": alert.get("description"),
    }


# ─── FastAPI WebSocket endpoint ──────────────────────────────────────────────

async def ws_endpoint(websocket: WebSocket) -> None:
    """
    FastAPI WebSocket handler. Register as a route::

        app.add_api_websocket_route("/ws/events", ws_endpoint)
    """
    await broadcaster.connect(websocket)
    try:
        # Send a welcome/handshake message
        await websocket.send_text(json.dumps({
            "event": "CONNECTED",
            "ts":    time.time(),
            "message": "ICSI live event stream connected.",
        }))
        # Keep the connection alive until the client disconnects
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Handle ping/pong or client messages
                if data == "ping":
                    await websocket.send_text(json.dumps({"event": "PONG", "ts": time.time()}))
            except asyncio.TimeoutError:
                # Send a heartbeat to keep the connection alive
                await websocket.send_text(json.dumps({"event": "HEARTBEAT", "ts": time.time()}))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug(f"WS connection error: {e}")
    finally:
        await broadcaster.disconnect(websocket)
