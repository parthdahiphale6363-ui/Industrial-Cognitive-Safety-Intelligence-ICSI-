import json
import os
from typing import Any, Callable, Dict, Optional, Tuple


def evaluate_model(
    model_path: str,
    data_yaml: str,
    imgsz: int = 640,
    batch_size: int = 16,
    device: Optional[str] = None,
    conf_floor: float = 0.50,
    best_score_path: Optional[str] = "training/best_score.json",
    model_loader: Optional[Callable[[str], Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Evaluates a YOLO model on a validation dataset, computes mAP@0.5:0.95 (and mAP@0.5),
    verifies it meets a configurable floor (default 0.50), and performs a no-regression
    check against a stored best_score.json.
    """
    if model_loader is not None:
        model = model_loader(model_path)
    else:
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
        except ImportError:
            raise ImportError("Ultralytics package is required when no custom model_loader is provided.")

    val_args: Dict[str, Any] = {
        "data": data_yaml,
        "imgsz": imgsz,
        "batch": batch_size,
    }
    if device is not None:
        val_args["device"] = device

    metrics = model.val(**val_args)
    map50_95: float = float(metrics.box.map) if hasattr(metrics, "box") else 0.0
    map50: float = float(metrics.box.map50) if hasattr(metrics, "box") else 0.0

    eval_summary: Dict[str, Any] = {
        "model_path": model_path,
        "map50_95": map50_95,
        "map50": map50,
        "meets_floor": map50_95 >= conf_floor,
    }

    if map50_95 < conf_floor:
        raise ValueError(
            f"Model evaluation failed: mAP@0.5:0.95 ({map50_95:.4f}) is below floor ({conf_floor:.4f})"
        )

    if best_score_path and os.path.exists(best_score_path):
        with open(best_score_path, "r", encoding="utf-8") as f:
            prev_best = json.load(f)
        prev_score = float(prev_best.get("map50_95", prev_best.get("map", 0.0)))
        if map50_95 < prev_score:
            raise ValueError(
                f"Regression detected: new mAP@0.5:0.95 ({map50_95:.4f}) is lower than previous best ({prev_score:.4f})"
            )

    return map50_95, eval_summary


def update_best_score(
    score: float,
    model_path: str,
    best_score_path: str = "training/best_score.json",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Updates the best_score.json file with new best score and metadata."""
    payload: Dict[str, Any] = {
        "map50_95": score,
        "model_path": model_path,
    }
    if metadata:
        payload.update(metadata)
    os.makedirs(os.path.dirname(os.path.abspath(best_score_path)), exist_ok=True)
    with open(best_score_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
