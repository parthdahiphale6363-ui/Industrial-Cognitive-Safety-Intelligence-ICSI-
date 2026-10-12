import argparse
import os
from ultralytics import YOLO
from validate_dataset import validate_dataset
from registry import promote_model

def train(data_yaml: str, epochs: int, batch_size: int, base_model: str, use_wandb: bool, project_name: str):
    print(f"Validating dataset at {data_yaml}...")
    validate_dataset(data_yaml)
    
    print(f"Loading base model {base_model}...")
    model = YOLO(base_model)
    
    import torch
    if not torch.cuda.is_available():
        print("WARNING: No GPU detected! Training YOLO on CPU will be extremely slow. "
              "Consider terminating this job if you meant to use a GPU.")
              
    train_args = {
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch_size,
        "project": project_name,
        "name": "fine_tune",
        "exist_ok": True
    }
    
    if use_wandb:
        print("WandB integration enabled. (Make sure you have run 'wandb login')")
        train_args["project"] = project_name
        # Wandb callbacks are automatically managed by Ultralytics if wandb is installed
        
    print("Starting training...")
    results = model.train(**train_args)
    
    # After training, evaluate on test set or use validation mAP50
    # Usually results contain metrics
    map50 = results.box.map50 if hasattr(results, 'box') else 0.0
    
    weights_path = os.path.join(project_name, "fine_tune", "weights", "best.pt")
    
    print(f"Training completed. Best weights saved to: {weights_path}")
    print(f"Achieved mAP50: {map50:.4f}")
    
    # Attempt promotion
    promote_model(weights_path, map50, description=f"Fine-tuned for {epochs} epochs")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Fine-Tuning Pipeline")
    parser.add_argument("--data", type=str, default="training/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model weights")
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--project", type=str, default="yolo_ppe_training", help="Output project directory name")
    
    args = parser.parse_args()
    
    train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        base_model=args.model,
        use_wandb=args.wandb,
        project_name=args.project
    )
