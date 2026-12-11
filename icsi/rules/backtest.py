"""
Rule backtesting.

backtest_real     — scores a rule against the stored scene frames of the labelled clips in
                    the ground-truth file (clip-level precision / recall). A clip counts only
                    once it has been analysed by the investigation pipeline (POST
                    /api/investigation/start), which stores its scene frames.
backtest_synthetic — runs a rule over generated frames; there are no labels, so it reports
                    hits only.
"""
import json
import os
from typing import Any, Dict, List, Optional, Set

from icsi.paths import PROJECT_ROOT
from icsi.rules.dsl import Condition, LogicalOp, Rule
from icsi.rules.engine import RuleEngine

DEFAULT_GT_PATH = os.path.join(PROJECT_ROOT, "tests", "data", "incidents_gt.json")

# Ground-truth incident type -> rule DSL states that detect it.
GT_TYPE_STATES = {
    "WORKER_FALL": {"fallen", "slumped"},
    "PPE_VIOLATION": {"missing_ppe"},
}


def default_gt_path() -> str:
    return os.environ.get("ICSI_GT_PATH") or DEFAULT_GT_PATH


def rule_states(logic: Any) -> Set[str]:
    """States a rule tests for (outside NOT branches)."""
    if isinstance(logic, Condition):
        return {logic.state} if logic.state else set()
    if isinstance(logic, LogicalOp) and logic.op != "NOT":
        out: Set[str] = set()
        for c in logic.conditions:
            out |= rule_states(c)
        return out
    return set()


class Backtester:
    def __init__(self, event_store=None):
        self.engine = RuleEngine()
        self._store = event_store

    @property
    def store(self):
        if self._store is None:
            from icsi.events.store import get_event_store
            self._store = get_event_store()
        return self._store

    def backtest_real(self, rule: Rule, gt_path: Optional[str] = None) -> Dict[str, Any]:
        """Clip-level precision/recall of `rule` over analysed ground-truth clips."""
        gt_path = gt_path or default_gt_path()
        if not os.path.exists(gt_path):
            return {"error": f"Ground truth file {gt_path} not found"}
        try:
            with open(gt_path, "r", encoding="utf-8") as f:
                incidents = json.load(f).get("incidents", [])
        except (OSError, ValueError, AttributeError) as e:
            return {"error": f"Ground truth file {gt_path} is not valid: {e}"}

        # Labels per clip (a clip may carry several incidents).
        clips: Dict[str, Set[str]] = {}
        for inc in incidents:
            if isinstance(inc, dict) and inc.get("video_file"):
                clips.setdefault(inc["video_file"], set()).add(str(inc.get("type", "")))

        states = rule_states(rule.logic)
        tp = fp = fn = 0
        per_clip: List[Dict[str, Any]] = []
        not_analysed: List[str] = []

        for clip, types in clips.items():
            video = self.store.find_latest_video(clip)
            if not video:
                not_analysed.append(clip)
                continue
            frames = self.store.get_scene_frames(video["id"])
            hits = self.engine.evaluate_timeline(rule, frames)
            expected = any(states & GT_TYPE_STATES.get(t, set()) for t in types)
            if hits and expected:
                tp += 1
                outcome = "TP"
            elif hits:
                fp += 1
                outcome = "FP"
            elif expected:
                fn += 1
                outcome = "FN"
            else:
                outcome = "TN"
            per_clip.append({
                "clip": clip,
                "video_id": video["id"],
                "labels": sorted(types),
                "frames": len(frames),
                "hits": len(hits),
                "first_hit_s": hits[0]["timestamp_s"] if hits else None,
                "outcome": outcome,
            })

        if not per_clip:
            return {
                "error": "None of the ground-truth clips has been analysed yet. "
                         "Run an investigation on them first: " + ", ".join(sorted(not_analysed))
            }

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "clips_evaluated": len(per_clip),
            "clips_not_analysed": sorted(not_analysed),
            "per_clip": per_clip,
        }

    def backtest_synthetic(self, rule: Rule, frames: list) -> Dict[str, Any]:
        """Run the rule over generated frames. Synthetic scenarios carry no labels: hits only."""
        hits = self.engine.evaluate_timeline(rule, frames)
        return {
            "frames_evaluated": len(frames),
            "hits": len(hits),
            "first_hit_s": hits[0]["timestamp_s"] if hits else None,
        }
