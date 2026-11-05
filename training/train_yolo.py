import argparse
import os

from evaluate import evaluate_model, update_best_score
from registry import promote_model
from validate_dataset import validate_dataset


def train(
    data_yaml: str,
    epochs: int = 100,
    batch_size: int = 16,
    base_model: str = "yolov8m.pt",
    imgsz: int = 640,
    patience: int = 20,
    seed: int = 42,
    augment: bool = True,
    conf_floor: float = 0.50,
    best_score_path: str = "training/best_score.json",
    use_wandb: bool = False,
    project_name: str = "yolo_ppe_training",
) -> None:
    """
    Fine-tunes a YOLO model with configurable accuracy-oriented hyperparameters,
    validates dataset first, evaluates mAP@0.5:0.95 with floor and no-regression checks,
    and conditionally promotes the model in the registry.
    """
    print(f"Validating dataset at {data_yaml}...")
    validate_dataset(data_yaml)

    from ultralytics import YOLO

    print(f"Loading base model {base_model}...")
    model = YOLO(base_model)

    import torch

    if not torch.cuda.is_available():
        print(
            "WARNING: No GPU detected! Training YOLO on CPU will be extremely slow. "
            "Consider terminating this job if you meant to use a GPU."
        )

    # Configurable training arguments with accuracy-oriented trade-offs
    train_args = {
        "data": data_yaml,
        "epochs": epochs,         # Higher epochs yield better convergence at the cost of training time
        "batch": batch_size,      # Batch size balances VRAM usage and gradient stability
        "imgsz": imgsz,           # Larger resolution improves small object detection (PPE) at compute cost
        "patience": patience,     # Early stopping patience prevents overfitting while allowing plateaus
        "seed": seed,             # Deterministic seed ensures reproducible training runs
        "augment": augment,       # Data augmentation improves generalizability but slows training
        "project": project_name,
        "name": "fine_tune",
        "exist_ok": True,
    }

    if use_wandb:
        print("WandB integration enabled. (Make sure you have run 'wandb login')")
        train_args["project"] = project_name

    print("Starting training...")
    model.train(**train_args)

    weights_path = os.path.join(project_name, "fine_tune", "weights", "best.pt")
    print(f"Training completed. Best weights saved to: {weights_path}")

    # Rigorous evaluation against floor and previous best score (no regression)
    print("Running post-training evaluation with regression and floor checks...")
    try:
        map50_95, summary = evaluate_model(
            model_path=weights_path,
            data_yaml=data_yaml,
            imgsz=imgsz,
            batch_size=batch_size,
            conf_floor=conf_floor,
            best_score_path=best_score_path,
        )
        print(f"Evaluation passed: mAP@0.5:0.95={map50_95:.4f}, mAP@0.5={summary.get('map50', 0.0):.4f}")

        # Update best score benchmark record
        update_best_score(
            score=map50_95,
            model_path=weights_path,
            best_score_path=best_score_path,
            metadata={"epochs": epochs, "base_model": base_model, "imgsz": imgsz},
        )

        # Attempt registry promotion
        desc = f"Fine-tuned {base_model} for {epochs} epochs"
        if map50_95 >= conf_floor:
            promote_model(weights_path, map50_95, description=desc, floor=conf_floor)
        else:
            print(f"Model below floor ({map50_95:.4f} < {conf_floor:.4f}). Not promoted.")
    except ValueError as e:
        print(f"Model REJECTED from promotion: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO Fine-Tuning Pipeline with Evaluation and Model Governance"
    )
    # Accuracy-oriented defaults:
    # 1. model: 'yolov8m.pt' (medium) provides better feature extraction for small PPE than nano
    # 2. imgsz: 640 preserves high-resolution details of helmets/glasses vs 320/416
    # 3. epochs: 100 ensures complete convergence; paired with patience=20 to stop early if plateaued
    # 4. patience: 20 prevents early termination on noisy validation epochs
    # 5. seed: 42 for experiment reproducibility
    # 6. augment: enabled for robustness to varied site lighting and camera angles
    parser.add_argument(
        "--data", type=str, default="training/data.yaml", help="Path to data.yaml"
    )
    parser.add_argument(
        "--model", type=str, default="yolov8m.pt", help="Base model weights (trade-off: size vs accuracy)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Image resolution (trade-off: detail vs VRAM/speed)"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Training epochs (trade-off: convergence vs training time)"
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="Batch size (trade-off: gradient variance vs VRAM)"
    )
    parser.add_argument(
        "--patience", type=int, default=20, help="Early stopping patience (trade-off: early exit vs convergence)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no-augment", dest="augment", action="store_false", help="Disable training data augmentation"
    )
    parser.add_argument(
        "--conf-floor", type=float, default=0.50, help="Minimum acceptable mAP@0.5:0.95 floor"
    )
    parser.add_argument(
        "--best-score-path", type=str, default="training/best_score.json", help="Path to best_score.json"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable WandB logging"
    )
    parser.add_argument(
        "--project", type=str, default="yolo_ppe_training", help="Output project directory name"
    )

    args = parser.parse_args()

    train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        base_model=args.model,
        imgsz=args.imgsz,
        patience=args.patience,
        seed=args.seed,
        augment=args.augment,
        conf_floor=args.conf_floor,
        best_score_path=args.best_score_path,
        use_wandb=args.wandb,
        project_name=args.project,
    )
