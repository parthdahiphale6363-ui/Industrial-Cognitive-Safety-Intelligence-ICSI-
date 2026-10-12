"""
icsi/vlm_investigator.py — Optional Vision-Language Model (VLM) Investigation Layer.

Triggered ONLY for confirmed Level 3 emergencies or ambiguous incidents.
Provides secondary scene explanation without triggering primary alerts.
"""
import logging
from typing import Dict, Any, Optional
from icsi.groq_service import sentinel_analyze_vision

logger = logging.getLogger("icsi.vlm_investigator")


class VLMInvestigator:
    """Optional VLM secondary investigation module."""

    @staticmethod
    def investigate_incident_image(base64_image: str, incident: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze incident keyframe image using Vision LLM.
        """
        try:
            res = sentinel_analyze_vision(base64_image)
            if res.get("status") == "SUCCESS":
                data = res.get("data", {})
                return {
                    "vlm_status": "SUCCESS",
                    "scene_description": data.get("description", "Secondary VLM analysis completed."),
                    "observed_hazards": data.get("hazards", []),
                    "suggested_response": data.get("recommendation", "Verify scene safety and dispatch officer."),
                }
        except Exception as e:
            logger.warning(f"VLM investigation notice: {e}")

        return {
            "vlm_status": "FALLBACK",
            "scene_description": f"Incident frame observed for worker {incident.get('worker_id', 'Unknown')}.",
            "observed_hazards": incident.get("evidence", []),
            "suggested_response": "Perform manual inspection of active zone.",
        }
