"""
icsi/inference_device.py — one place that decides where the vision models run.

ICSI_DEVICE selects the device for every Ultralytics model (PPE detector, COCO persons/phones,
pose):
    auto  (default) the first CUDA GPU when PyTorch was built with CUDA and sees one, else CPU
    cuda | cuda:N   a GPU; falls back to CPU with a warning if none is usable
    cpu             always the CPU

ICSI_HALF=1 runs the models in FP16 on a GPU (faster, tiny numeric differences); it is ignored
on the CPU, which has no FP16 path.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict

logger = logging.getLogger("ICSI-Device")


@lru_cache(maxsize=1)
def inference_device() -> str:
    """The torch device string the models run on ("cuda:0" or "cpu")."""
    wanted = os.getenv("ICSI_DEVICE", "auto").strip().lower() or "auto"
    if wanted == "cpu":
        return "cpu"
    try:
        import torch
        cuda_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception as e:  # torch missing or broken CUDA runtime
        logger.warning(f"PyTorch CUDA check failed ({e}); running on CPU.")
        return "cpu"
    if not cuda_ok:
        if wanted != "auto":
            logger.warning(f"ICSI_DEVICE={wanted} but no CUDA GPU is usable; running on CPU.")
        return "cpu"
    if wanted in ("auto", "cuda", "gpu"):
        return "cuda:0"
    if wanted.startswith("cuda:"):
        index = wanted.split(":", 1)[1]
        if index.isdigit() and int(index) < torch.cuda.device_count():
            return wanted
        logger.warning(f"ICSI_DEVICE={wanted} does not exist; using cuda:0.")
        return "cuda:0"
    logger.warning(f"Unknown ICSI_DEVICE={wanted}; using auto.")
    return "cuda:0"


def use_half() -> bool:
    return inference_device().startswith("cuda") and os.getenv("ICSI_HALF", "0").strip() in ("1", "true", "yes")


def predict_kwargs() -> Dict[str, Any]:
    """Keyword arguments for an Ultralytics model call (``quantize`` replaced the old ``half``)."""
    return {"device": inference_device(), "quantize": 16 if use_half() else 32}


def coco_model_name() -> str:
    """COCO weights for the person / cell-phone pass.

    ICSI_COCO_MODEL names a file (e.g. yolov8s.pt); "auto" (default) picks yolov8m on a GPU,
    where it costs ~15 ms a frame and finds a phone held at the ear that yolov8n misses
    entirely, and yolov8n on a CPU, where the larger model would cut the frame rate too far.
    """
    wanted = os.getenv("ICSI_COCO_MODEL", "auto").strip() or "auto"
    if wanted.lower() != "auto":
        return wanted
    return "yolov8m.pt" if inference_device().startswith("cuda") else "yolov8n.pt"


def device_info() -> Dict[str, Any]:
    """Device summary for /health and the UI."""
    device = inference_device()
    info: Dict[str, Any] = {"device": device, "half": use_half(), "name": "CPU", "coco_model": coco_model_name()}
    if device.startswith("cuda"):
        try:
            import torch
            idx = int(device.split(":", 1)[1]) if ":" in device else 0
            info["name"] = torch.cuda.get_device_name(idx)
            info["cuda"] = torch.version.cuda
        except Exception:
            pass
    return info
