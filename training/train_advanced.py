"""
training/train_advanced.py — Advanced Training and Model Promotion Pipeline.

Automates high-epoch fine-tuning on the clean derived split, followed by
metric validation against the strict 0.50 mAP floor and automatic promotion
into training/registry_meta.json.

Usage:
    python training/train_advanced.py --epochs 50 --batch 16 --imgsz 640 --device 0
    python training/train_advanced.py --epochs 10 --batch 8 --device cpu   # local test
"""
import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger("training.train_advanced")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_training(
    data_yaml: str = "training/data.yaml",
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "cpu",
    project: str = "runs/detect",
    name: str = "ppe_advanced",
    auto_promote: bool = True,
):
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics is required for training. Install with: pip install ultralytics")
        sys.exit(1)

    data_path = Path(data_yaml).resolve()
    if not data_path.exists():
        logger.error(f"Dataset config not found at: {data_path}")
        sys.exit(1)

    logger.info("============================================================")
    logger.info("  Starting Advanced ICSI PPE Detection Training")
    logger.info(f"  Model:   {base_model}")
    logger.info(f"  Dataset: {data_path}")
    logger.info(f"  Epochs:  {epochs} | Batch: {batch} | Imgsz: {imgsz} | Device: {device}")
    logger.info("============================================================")

    model = YOLO(base_model)
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        mosaic=1.0,
        mixup=0.15,
        fliplr=0.5,
        degrees=10.0,
        verbose=True,
    )

    save_dir = Path(getattr(results, "save_dir", Path(project) / name))
    best_pt = save_dir / "weights" / "best.pt"
    logger.info(f"Training completed. Best weights saved at: {best_pt}")

    if not best_pt.exists():
        logger.warning(f"best.pt not found at expected path: {best_pt}")
        return str(best_pt)

    # Automated Evaluation & Registry Gating
    if auto_promote:
        from training.evaluate import evaluate_model
        from training.registry import promote_model

        logger.info("Evaluating trained weights against quality gate...")
        eval_res = evaluate_model(weights_path=str(best_pt), data_yaml=str(data_path), floor=0.50)
        score = eval_res.get("map50_95", 0.0)
        passed = eval_res.get("passed", False)
        logger.info(f"Evaluation mAP@0.5:0.95: {score:.4f} (passed={passed})")

        if eval_res.get("passed"):
            logger.info("Quality floor passed! Promoting weights to active model registry...")
            meta = promote_model(weights_path=str(best_pt), notes=f"Trained {epochs} epochs on {data_yaml} ({name})")
            logger.info(f"Model successfully promoted: {meta.get('active_version')} -> {meta.get('active_model_path')}")
        else:
            logger.warning(
                f"Trained model scored {eval_res.get('map50_95', 0.0):.4f}, which does not satisfy the 0.50 floor. "
                "Weights retained in runs/ but not promoted."
            )

    return str(best_pt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced PPE YOLOv8 Training")
    parser.add_argument("--data", default="training/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained base model")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--device", default="cpu", help="Device (cpu, 0, cuda)")
    parser.add_argument("--project", default="runs/detect", help="Output project directory")
    parser.add_argument("--name", default="ppe_advanced", help="Run experiment name")
    parser.add_argument("--no-promote", action="store_true", help="Skip automatic promotion")

    args = parser.parse_args()
    run_training(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        auto_promote=not args.no_promote,
    )
