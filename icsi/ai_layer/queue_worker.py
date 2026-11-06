"""
icsi/ai_layer/queue_worker.py — Asynchronous Background Verification Queue & Worker.

Enforces:
1. Non-blocking asynchronous processing (detection loop never waits for AI model).
2. Circuit Breaker (opens after N consecutive failures, retries after cooldown).
3. Daily Call Cap (ICSI_AI_DAILY_CAP, default 200).
4. Incident ID Result Cache (deduplication).
5. Graceful shutdown.
"""
from datetime import datetime, date
import logging
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from icsi.ai_layer.verifier import verify_incident

logger = logging.getLogger("icsi.ai_layer.queue_worker")


class CircuitBreaker:
    """Tracks consecutive provider failures and opens circuit when threshold exceeded."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.is_open = False
        self._lock = threading.Lock()

    def record_success(self):
        with self._lock:
            self.failure_count = 0
            self.is_open = False

    def record_failure(self):
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.is_open = True
                logger.warning(
                    f"Circuit breaker OPENED after {self.failure_count} consecutive failures. "
                    f"Cooling down for {self.recovery_timeout}s."
                )

    def can_attempt(self) -> bool:
        with self._lock:
            if not self.is_open:
                return True
            # Check if cooldown elapsed
            if time.time() - self.last_failure_time >= self.recovery_timeout:
                logger.info("Circuit breaker cooldown elapsed. Attempting half-open retry.")
                return True
            return False


class DailyCapTracker:
    """Enforces daily call limits."""

    def __init__(self, daily_cap: Optional[int] = None):
        self.daily_cap = daily_cap if daily_cap is not None else int(os.environ.get("ICSI_AI_DAILY_CAP", 200))
        self.current_date = date.today()
        self.calls_today = 0
        self._lock = threading.Lock()

    def can_call(self) -> bool:
        with self._lock:
            today = date.today()
            if today != self.current_date:
                self.current_date = today
                self.calls_today = 0
            return self.calls_today < self.daily_cap

    def increment(self):
        with self._lock:
            today = date.today()
            if today != self.current_date:
                self.current_date = today
                self.calls_today = 0
            self.calls_today += 1


class VerificationQueueWorker:
    """Background worker processing incident verification requests."""

    def __init__(self, daily_cap: Optional[int] = None):
        self._queue: queue.Queue = queue.Queue(maxsize=100)
        self._results_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        self.circuit_breaker = CircuitBreaker()
        self.daily_cap = DailyCapTracker(daily_cap=daily_cap)

    def start(self):
        """Start the background worker thread."""
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True, name="ICSIVerifierWorker")
        self._worker_thread.start()
        logger.info("VerificationQueueWorker started.")

    def stop(self, timeout: float = 2.0):
        """Gracefully stop the background worker thread."""
        self._running = False
        try:
            self._queue.put_nowait(None)  # Sentinel to unblock get()
        except Exception:
            pass
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        logger.info("VerificationQueueWorker stopped.")

    def enqueue(
        self,
        incident: Dict[str, Any],
        keyframes: Optional[List[Any]] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> bool:
        """
        Non-blocking enqueue of an incident for background AI verification.
        Returns True if enqueued, False if dropped due to full queue or duplicate.
        """
        inc_id = incident.get("incident_id")
        if not inc_id:
            return False

        # Deduplication check
        with self._cache_lock:
            if inc_id in self._results_cache:
                return False

        try:
            self._queue.put_nowait((incident, keyframes or [], callback))
            return True
        except queue.Full:
            logger.warning(f"Verification queue full. Dropped incident: {inc_id}")
            return False

    def get_result(self, incident_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached verification result."""
        with self._cache_lock:
            return self._results_cache.get(incident_id)

    def _run_loop(self):
        while self._running:
            try:
                item = self._queue.get(timeout=0.5)
                if item is None:
                    break

                incident, keyframes, callback = item
                inc_id = incident.get("incident_id", "")

                # 1. Circuit breaker & daily cap checks
                if not self.circuit_breaker.can_attempt():
                    result = {
                        "verdict": "uncertain",
                        "reason": "Circuit breaker OPEN due to consecutive failures",
                        "model": "circuit_breaker",
                    }
                elif not self.daily_cap.can_call():
                    result = {
                        "verdict": "uncertain",
                        "reason": "Daily AI verification call cap exceeded",
                        "model": "cap_exceeded",
                    }
                else:
                    self.daily_cap.increment()
                    result = verify_incident(incident, keyframes=keyframes)

                    # Update circuit breaker
                    if result.get("reason", "").startswith("Verification error") or "failed" in result.get("reason", ""):
                        self.circuit_breaker.record_failure()
                    else:
                        self.circuit_breaker.record_success()

                # Store in cache
                with self._cache_lock:
                    self._results_cache[inc_id] = result
                    # Prune old cache if too large
                    if len(self._results_cache) > 500:
                        oldest_keys = list(self._results_cache.keys())[:100]
                        for k in oldest_keys:
                            self._results_cache.pop(k, None)

                # Execute optional callback
                if callback:
                    try:
                        callback(result)
                    except Exception as cb_err:
                        logger.warning(f"Verification callback error: {cb_err}")

                self._queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in verification worker loop: {e}")


# Singleton instance
_QUEUE_WORKER: Optional[VerificationQueueWorker] = None


def get_queue_worker() -> VerificationQueueWorker:
    """Retrieve or initialize singleton verification queue worker."""
    global _QUEUE_WORKER
    if _QUEUE_WORKER is None:
        _QUEUE_WORKER = VerificationQueueWorker()
        _QUEUE_WORKER.start()
    return _QUEUE_WORKER

