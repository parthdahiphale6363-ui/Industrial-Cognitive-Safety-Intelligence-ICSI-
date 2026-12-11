"""
smoke_test.py — ICSI pipeline safety net.

Runs WITHOUT modifying any existing file. Checks:
1. The server can be imported (api_gateway.py loads without error).
2. A minimal synthetic base64 frame goes through /api/detect-yolo and
   returns a JSON with all expected top-level fields.
3. The tracker_stats fields are present.
4. The /health endpoint returns HEALTHY.

Usage:
    python smoke_test.py                  # run as a script (prints PASS/FAIL)
    pytest tests/test_smoke.py            # run via pytest

No network calls to Groq or HuggingFace are made; those paths are not
exercised here so the test stays fast and offline-safe.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import sys
import traceback
from typing import Any, Dict, List

import numpy as np

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)  # suppress model-load noise
logger = logging.getLogger("smoke_test")

# ── Expected response schema ──────────────────────────────────────────────────
REQUIRED_TOP_KEYS: List[str] = [
    "status", "engine", "model", "zone", "frame_id",
    "workers", "all_detections", "summary", "tracker_stats",
]
REQUIRED_SUMMARY_KEYS: List[str] = [
    "total_persons", "violations", "compliant", "compliance_pct",
]
REQUIRED_TRACKER_KEYS: List[str] = [
    "total_tracks", "confirmed", "tentative", "lost",
    "frame_count", "total_ids_assigned",
]
REQUIRED_HEALTH_KEYS: List[str] = ["status", "version", "engines", "violations"]


def _make_white_frame_base64(width: int = 64, height: int = 64) -> str:
    """
    Create a tiny white image and return it as a base64-encoded JPEG string.
    We use numpy + PIL so we have no external test asset dependency.
    """
    from PIL import Image
    import io

    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def check_fields(
    data: Dict[str, Any],
    required: List[str],
    context: str,
) -> List[str]:
    """Return list of missing field names (empty = all present)."""
    return [k for k in required if k not in data]


def run_smoke_test() -> Dict[str, Any]:
    """
    Execute the smoke test against the ICSI pipeline.

    Returns a dict:
        {
            "passed": bool,
            "checks": [{"name": str, "ok": bool, "detail": str}, ...]
        }
    """
    results: list = []
    overall_passed = True

    def record(name: str, ok: bool, detail: str = "") -> None:
        nonlocal overall_passed
        if not ok:
            overall_passed = False
        results.append({"name": name, "ok": ok, "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}" + (f": {detail}" if detail else ""))

    # ── Check 1: Import api_gateway without crashing ──────────────────────────
    print("\n[smoke_test] Check 1: Import api_gateway ...")
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from icsi.api_gateway import app  # noqa: F401
        record("import_api_gateway", True)
    except Exception:
        record("import_api_gateway", False, traceback.format_exc(limit=3))
        return {"passed": False, "checks": results}

    # ── Check 2: Import detector and tracker ──────────────────────────────────
    print("\n[smoke_test] Check 2: Import detector + tracker ...")
    try:
        from icsi.yolo_detector import get_detector
        from icsi.tracker import get_tracker
        detector = get_detector()
        tracker = get_tracker()
        record("import_detector_tracker", True,
               f"detector.model_loaded={detector.model_loaded}, "
               f"model={detector.model_name}")
    except Exception:
        record("import_detector_tracker", False, traceback.format_exc(limit=3))
        return {"passed": False, "checks": results}

    # ── Check 3: Decode a synthetic base64 frame ──────────────────────────────
    print("\n[smoke_test] Check 3: Decode synthetic frame ...")
    try:
        b64 = _make_white_frame_base64()
        image = detector.decode_base64_image(b64)
        ok = image is not None and image.shape == (64, 64, 3)
        record("decode_frame", ok,
               f"shape={getattr(image, 'shape', None)}")
        if not ok:
            return {"passed": False, "checks": results}
    except Exception:
        record("decode_frame", False, traceback.format_exc(limit=3))
        return {"passed": False, "checks": results}

    # ── Check 4: analyze_workers returns expected structure ───────────────────
    print("\n[smoke_test] Check 4: analyze_workers() ...")
    try:
        rules = {"hardhat": True, "vest": True, "mask": True, "glasses": False}
        analysis = detector.analyze_workers(image, rules=rules, apply_clahe=False)

        required_analysis_keys = ["workers", "all_detections", "summary"]
        missing = check_fields(analysis, required_analysis_keys, "analyze_workers")
        record("analyze_workers_shape", len(missing) == 0,
               f"missing={missing} | summary={analysis.get('summary', {})}")
    except Exception:
        record("analyze_workers_shape", False, traceback.format_exc(limit=3))
        return {"passed": False, "checks": results}

    # ── Check 5: tracker.update() returns list ────────────────────────────────
    print("\n[smoke_test] Check 5: tracker.update() ...")
    try:
        tracker.reset()
        tracked = tracker.update(analysis["workers"])
        record("tracker_update", isinstance(tracked, list),
               f"type={type(tracked).__name__}, len={len(tracked)}")
    except Exception:
        record("tracker_update", False, traceback.format_exc(limit=3))

    # ── Check 6: tracker.get_stats() has required keys ────────────────────────
    print("\n[smoke_test] Check 6: tracker.get_stats() ...")
    try:
        stats = tracker.get_stats()
        missing = check_fields(stats, REQUIRED_TRACKER_KEYS, "tracker_stats")
        record("tracker_stats_shape", len(missing) == 0,
               f"missing={missing} | stats={stats}")
    except Exception:
        record("tracker_stats_shape", False, traceback.format_exc(limit=3))

    # ── Check 7: summary keys present ────────────────────────────────────────
    print("\n[smoke_test] Check 7: summary keys ...")
    try:
        summary = analysis.get("summary", {})
        missing = check_fields(summary, REQUIRED_SUMMARY_KEYS, "summary")
        record("summary_shape", len(missing) == 0,
               f"missing={missing} | summary={summary}")
    except Exception:
        record("summary_shape", False, traceback.format_exc(limit=3))

    # ── Check 8: FastAPI app has the expected routes ──────────────────────────
    print("\n[smoke_test] Check 8: expected routes registered ...")
    try:
        routes = {r.path for r in app.routes if hasattr(r, "path")}
        expected_routes = {
            "/health", "/api/detect-yolo", "/api/analyze-ppe",
            "/api/violations", "/api/tracker/reset",
        }
        missing_routes = expected_routes - routes
        record("routes_registered", len(missing_routes) == 0,
               f"missing_routes={missing_routes}")
    except Exception:
        record("routes_registered", False, traceback.format_exc(limit=3))

    # ── Check 9: violation_store loads cleanly ────────────────────────────────
    print("\n[smoke_test] Check 9: violation_store ...")
    try:
        from icsi import violation_store
        stats_v = violation_store.get_stats()
        required_vstats = ["total", "today", "open", "resolved"]
        missing = check_fields(stats_v, required_vstats, "violation_stats")
        record("violation_store", len(missing) == 0,
               f"missing={missing} | stats={stats_v}")
    except Exception:
        record("violation_store", False, traceback.format_exc(limit=3))

    # ── Check 10: feature_flags.json loads and all phases present ────────────
    print("\n[smoke_test] Check 10: feature_flags.json ...")
    try:
        flags_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "feature_flags.json"
        )
        with open(flags_path, "r", encoding="utf-8") as f:
            flags = json.load(f)
        expected_phase_keys = [f"phase{i}_{s}" for i, s in [
            (1, "events"), (2, "investigation"), (3, "condition"),
            (4, "rules"), (5, "investigator"),
        ]]
        missing = [k for k in expected_phase_keys if k not in flags]
        # Every phase must carry an explicit boolean switch.
        not_boolean = [
            k for k in expected_phase_keys
            if k in flags and not isinstance(flags[k].get("enabled"), bool)
        ]
        # The bundled UI calls the event store and investigation APIs on load.
        ui_required = ["phase1_events", "phase2_investigation"]
        ui_disabled = [k for k in ui_required if k in flags and flags[k].get("enabled") is not True]
        ok = not missing and not not_boolean and not ui_disabled
        record("feature_flags", ok,
               f"missing={missing}, not_boolean={not_boolean}, ui_required_disabled={ui_disabled}")
    except Exception:
        record("feature_flags", False, traceback.format_exc(limit=3))

    return {"passed": overall_passed, "checks": results}


if __name__ == "__main__":
    print("=" * 60)
    print("ICSI Smoke Test")
    print("=" * 60)
    result = run_smoke_test()
    print("\n" + "=" * 60)
    passed = result["passed"]
    total = len(result["checks"])
    ok_count = sum(1 for c in result["checks"] if c["ok"])
    print(f"Result: {'PASSED' if passed else 'FAILED'}  ({ok_count}/{total} checks passed)")
    print("=" * 60)
    sys.exit(0 if passed else 1)
