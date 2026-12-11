"""
icsi/paths.py — Single source of truth for where ICSI keeps runtime data.

Set ICSI_DATA_DIR to relocate every database, upload, evidence clip and report
(the test suite does this so it never touches production data). Defaults to
<project>/data.
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir() -> str:
    return os.environ.get("ICSI_DATA_DIR") or os.path.join(PROJECT_ROOT, "data")


def data_path(*parts: str) -> str:
    return os.path.join(data_dir(), *parts)
