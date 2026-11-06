"""
icsi/ai_layer/verifier.py — Incident Verification Engine.

Validates an incident against keyframes using a vision model.
Enforces strict JSON schema validation, privacy pre-processing, and guard rails.
Never raises exceptions — always returns graceful fallback.
"""
import logging
import os
from typing import Any, Dict, List, Optional
from icsi.ai_layer.guard import apply_guardrails
from icsi.ai_layer.privacy import anonymize_worker_image
from icsi.ai_layer.providers import VisionProvider, get_vision_provider

logger = logging.getLogger("icsi.ai_layer.verifier")

PROMPT_VERSION = "v1.0"
VALID_VERDICTS = {"confirmed", "uncertain", "rejected"}

VERIFIER_PROMPT = """
You are an independent industrial safety vision auditor.
Examine the image crops and telemetry facts for the reported safety incident.
Determine if the incident is genuinely occurring (confirmed), definitely not occurring / false alarm (rejected), or ambiguous / occluded (uncertain).

Output ONLY valid JSON with this exact schema:
{
  "verdict": "confirmed" | "uncertain" | "rejected",
  "activity": "standing" | "walking" | "bending" | "lying" | "still" | "unknown",
  "ppe_visible": ["hardhat", "vest", "mask", "glasses"],
  "confidence": 0.0 to 1.0,
  "reason": "short explanation under 30 words"
}
"""


def verify_incident(
    incident: Dict[str, Any],
    keyframes: Optional[List[Any]] = None,
    provider: Optional[VisionProvider] = None,
) -> Dict[str, Any]:
    """
    Verify an incident using vision models.

    Parameters:
        incident: dict with measured telemetry
        keyframes: list of base64 image strings or numpy arrays
        provider: optional VisionProvider instance; defaults to get_vision_provider()

    Returns:
        {
            "verdict": "confirmed" | "uncertain" | "rejected",
            "activity": str,
            "ppe_visible": List[str],
            "confidence": float,
            "reason": str,
            "model": str,
            "prompt_version": str,
            "guard_flags": List[str]
        }
    """
    # Safe default fallback
    fallback: Dict[str, Any] = {
        "verdict": "uncertain",
        "activity": "unknown",
        "ppe_visible": [],
        "confidence": 0.0,
        "reason": "Verification initialized",
        "model": "unknown",
        "prompt_version": PROMPT_VERSION,
        "guard_flags": [],
    }

    try:
        active_provider = provider or get_vision_provider()
        model_name = getattr(active_provider, "model", "none")
        fallback["model"] = model_name

        # Extract measured facts
        facts = {
            "worker_id": incident.get("worker_id"),
            "event_type": incident.get("type"),
            "zone": incident.get("zone"),
            "severity_level": incident.get("severity_level"),
            "missing_ppe": incident.get("missing_ppe", []),
            "pose": incident.get("pose_data", {}),
        }

        # Privacy anonymization for cloud/non-local providers
        prepared_keyframes: List[str] = []
        is_cloud_provider = getattr(active_provider, "endpoint", "").startswith("https://")

        raw_frames = keyframes or []
        worker_bbox = incident.get("bbox") or incident.get("worker_bbox")

        for frame in raw_frames[:3]:
            if is_cloud_provider:
                anon_b64 = anonymize_worker_image(frame, worker_bbox=worker_bbox)
                if anon_b64 is None:
                    # Privacy check failed — block sending to cloud
                    logger.warning("Privacy anonymization failed for frame; falling back to uncertain")
                    fallback["reason"] = "Privacy face-blurring check failed; image not transmitted"
                    return fallback
                prepared_keyframes.append(anon_b64)
            else:
                if isinstance(frame, str):
                    prepared_keyframes.append(frame)

        # Call vision provider
        raw_result = active_provider.describe(
            keyframes=prepared_keyframes,
            facts=facts,
            prompt=VERIFIER_PROMPT,
        )

        # Validate schema
        validated = _validate_schema(raw_result, fallback)

        # Apply consistency guardrails (e.g. Level 3 emergencies never rejected)
        guarded = apply_guardrails(validated, facts, incident)
        return guarded

    except Exception as e:
        logger.warning(f"Incident verification failed: {e}")
        fallback["reason"] = f"Verification error: {str(e)[:100]}"
        return fallback


def _validate_schema(data: Any, fallback: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that provider output matches the required schema."""
    if not isinstance(data, dict):
        fb = dict(fallback)
        fb.setdefault("verdict", "uncertain")
        fb.setdefault("activity", "unknown")
        fb.setdefault("ppe_visible", [])
        fb.setdefault("confidence", 0.0)
        fb["reason"] = "Model returned non-dictionary response"
        return fb

    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in VALID_VERDICTS:
        verdict = "uncertain"

    activity = str(data.get("activity", "unknown")).strip().lower()
    ppe_visible = data.get("ppe_visible")
    if not isinstance(ppe_visible, list):
        ppe_visible = []
    ppe_visible = [str(item).strip().lower() for item in ppe_visible if isinstance(item, str)]

    try:
        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.0

    reason = str(data.get("reason", "")).strip()[:200]
    model = str(data.get("model", fallback["model"]))

    return {
        "verdict": verdict,
        "activity": activity,
        "ppe_visible": ppe_visible,
        "confidence": confidence,
        "reason": reason or "Parsed successfully",
        "model": model,
        "prompt_version": PROMPT_VERSION,
    }
