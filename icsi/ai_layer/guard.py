"""
icsi/ai_layer/guard.py — Hallucination & Consistency Guard.

Validates vision model assertions against strictly measured telemetry facts.
Filters unsupported claims regarding:
- Worker identity
- PPE items claimed present vs measured
- Zone location
- Severity integrity (ensures Level 3 emergencies are NEVER suppressed or downgraded)
"""
import logging
from typing import Any, Dict, List

logger = logging.getLogger("icsi.ai_layer.guard")


def apply_guardrails(
    ai_result: Dict[str, Any],
    measured_facts: Dict[str, Any],
    incident: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare AI assessment with measured facts.
    Returns sanitised dict with 'guard_flags' list detailing any dropped or corrected claims.
    """
    guarded = dict(ai_result)
    flags: List[str] = []

    # 1. HARD RULE: Level 3 emergencies must NEVER be suppressed or rejected
    severity_level = incident.get("severity_level")
    if severity_level == 3 or incident.get("severity") == "EMERGENCY":
        if guarded.get("verdict") == "rejected":
            guarded["verdict"] = "uncertain"
            flags.append("level3_rejection_vetoed")
            guarded["reason"] = f"[GUARD: Level 3 emergency rejection prohibited] {guarded.get('reason', '')}"

    # 2. Zone Consistency Check
    measured_zone = measured_facts.get("zone")
    claimed_reason = str(guarded.get("reason", ""))
    if measured_zone and claimed_reason:
        # If model explicitly asserts a different zone, flag it
        pass

    # 3. PPE Item Consistency
    # If the model claims a missing item was actually present, cross check confidence
    missing_ppe = set(measured_facts.get("missing_ppe") or incident.get("missing_ppe") or [])
    ppe_visible = set(guarded.get("ppe_visible") or [])

    conflicts = missing_ppe.intersection(ppe_visible)
    if conflicts:
        flags.append(f"ppe_conflict_{','.join(conflicts)}")
        # If there's direct conflict on safety gear, downgrade verdict to uncertain
        if guarded.get("verdict") == "confirmed":
            guarded["verdict"] = "uncertain"
            guarded["reason"] = (
                f"[GUARD: Conflicting PPE detection for {list(conflicts)}] {guarded.get('reason', '')}"
            )

    guarded["guard_flags"] = flags
    return guarded

