"""
tests/test_smoke.py — pytest wrapper around smoke_test.run_smoke_test().

Each check in the smoke test becomes an individual pytest assertion so failures
are reported per-check, not as a single blob.
"""
from __future__ import annotations

import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from smoke_test import run_smoke_test


@pytest.fixture(scope="module")
def smoke_results():
    """Run the smoke test once per module and share results across tests."""
    return run_smoke_test()


def _find_check(results: list, name: str) -> dict:
    """Return the first check result matching `name`."""
    for c in results:
        if c["name"] == name:
            return c
    return {"name": name, "ok": False, "detail": "CHECK NOT FOUND"}


def test_import_api_gateway(smoke_results):
    c = _find_check(smoke_results["checks"], "import_api_gateway")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_import_detector_tracker(smoke_results):
    c = _find_check(smoke_results["checks"], "import_detector_tracker")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_decode_frame(smoke_results):
    c = _find_check(smoke_results["checks"], "decode_frame")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_analyze_workers_shape(smoke_results):
    c = _find_check(smoke_results["checks"], "analyze_workers_shape")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_tracker_update(smoke_results):
    c = _find_check(smoke_results["checks"], "tracker_update")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_tracker_stats_shape(smoke_results):
    c = _find_check(smoke_results["checks"], "tracker_stats_shape")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_summary_shape(smoke_results):
    c = _find_check(smoke_results["checks"], "summary_shape")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_routes_registered(smoke_results):
    c = _find_check(smoke_results["checks"], "routes_registered")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_violation_store(smoke_results):
    c = _find_check(smoke_results["checks"], "violation_store")
    assert c["ok"], f"FAILED: {c['detail']}"


def test_feature_flags(smoke_results):
    c = _find_check(smoke_results["checks"], "feature_flags")
    assert c["ok"], f"FAILED: {c['detail']}"
