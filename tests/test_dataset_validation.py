import pytest
import os
import sys
import tempfile
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "training"))
from validate_dataset import validate_dataset

def test_validate_dataset_leakage(tmp_path):
    # Setup dummy data structure in a temp directory
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    
    # Create files that indicate leakage (same video prefix)
    (train_dir / "vid1_frame001.jpg").touch()
    (val_dir / "vid1_frame002.jpg").touch() # Leakage!
    
    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, 'w') as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"}
        }, f)
        
    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_class_mismatch(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    
    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, 'w') as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "helmet"} # Wrong class name
        }, f)
        
    with pytest.raises(ValueError, match="Class mismatch!"):
        validate_dataset(str(data_yaml))
