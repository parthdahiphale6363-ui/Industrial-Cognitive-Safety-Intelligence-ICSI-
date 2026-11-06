"""
icsi/ai_layer/metrics.py — AI Verification Performance & Governance Metrics.

Joins AI verifier verdicts with human admin feedback to compute:
- Total verification counts (confirmed, uncertain, rejected)
- Precision, Recall, and F1 score against human ground truth
- False-alarm reduction rate
- Breakdown by incident type and zone/camera
"""
import logging
from typing import Any, Dict, List, Optional
from icsi.feedback_store import FeedbackStore
from icsi.ai_layer.queue_worker import get_queue_worker

logger = logging.getLogger("icsi.ai_layer.metrics")


def compute_metrics(
    feedback_store: Optional[FeedbackStore] = None,
    queue_worker: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Compute performance metrics by joining human feedback with AI verifier verdicts.
    Handles empty data gracefully with 0.0 metrics.
    """
    store = feedback_store or FeedbackStore()
    worker = queue_worker or get_queue_worker()

    feedback_records = store.get_all_feedback(limit=500)

    tp = 0  # AI confirmed, Admin confirmed
    fp = 0  # AI confirmed, Admin false_alarm
    fn = 0  # AI rejected, Admin confirmed
    tn = 0  # AI rejected, Admin false_alarm
    uncertain_count = 0

    per_zone: Dict[str, Dict[str, int]] = {}

    for fb in feedback_records:
        inc_id = fb.get("incident_id")
        human_label = fb.get("label")  # 'confirmed' | 'false_alarm'
        zone = fb.get("zone", "default") or "default"

        if zone not in per_zone:
            per_zone[zone] = {"confirmed": 0, "false_alarm": 0, "total": 0}
        per_zone[zone]["total"] += 1
        if human_label in per_zone[zone]:
            per_zone[zone][human_label] += 1

        ai_res = worker.get_result(inc_id)
        if not ai_res:
            continue

        verdict = ai_res.get("verdict")
        if verdict == "uncertain":
            uncertain_count += 1
        elif verdict == "confirmed":
            if human_label == "confirmed":
                tp += 1
            elif human_label == "false_alarm":
                fp += 1
        elif verdict == "rejected":
            if human_label == "confirmed":
                fn += 1
            elif human_label == "false_alarm":
                tn += 1

    total_evaluated = tp + fp + fn + tn
    precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
    f1 = round(2 * (precision * recall) / (precision + recall), 3) if (precision + recall) > 0 else 0.0

    # False-alarm reduction: proportion of false alarms correctly identified/rejected by AI
    human_false_alarms = fp + tn
    false_alarm_reduction_pct = round((tn / human_false_alarms) * 100.0, 1) if human_false_alarms > 0 else 0.0

    feedback_stats = store.get_stats()

    return {
        "status": "SUCCESS",
        "sample_size": len(feedback_records),
        "total_evaluated": total_evaluated,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "uncertain": uncertain_count},
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_alarm_reduction_pct": false_alarm_reduction_pct,
        "feedback_counts": feedback_stats,
        "per_zone": per_zone,
    }

