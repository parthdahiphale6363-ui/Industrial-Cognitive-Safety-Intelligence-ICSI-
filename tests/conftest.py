"""
Test-suite isolation.

Every ICSI store (events DB, job store, feedback DB, violations JSON, evidence,
reports, uploads) resolves its location through icsi.paths.data_dir(), which
honours ICSI_DATA_DIR. Setting it here, before any icsi module is imported by a
test module, keeps the suite from reading or writing the production data/ folder.
"""
import os
import shutil
import tempfile

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="icsi_test_data_")
os.environ["ICSI_DATA_DIR"] = _TEST_DATA_DIR
# Live-stream vision checks call the local model in the background; tests that need them
# drive icsi.vision_confirm.VisionConfirmer directly with a fake model.
os.environ["ICSI_VISION_CONFIRM"] = "0"
os.environ["ICSI_WARMUP"] = "0"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)
