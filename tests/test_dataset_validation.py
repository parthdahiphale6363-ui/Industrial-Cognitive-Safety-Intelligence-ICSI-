import os
import sys

import pytest
import yaml

# Ensure the training module is on the import path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "training"))
from validate_dataset import validate_dataset


# Helper to write a dummy image file with unique content
def _write_image(path: str, content: bytes):
    with open(path, "wb") as f:
        f.write(content)

def test_validate_dataset_leakage(tmp_path):
    # Setup directories
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Same prefix, same extension – should trigger leakage detection
    _write_image(str(train_dir / "vid1_frame001.jpg"), b"train1")
    _write_image(str(val_dir / "vid1_frame002.jpg"), b"val1")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_leakage_extension_mismatch(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Same prefix but different extensions – should still be detected and mention the filename
    _write_image(str(train_dir / "vid2_frame001.jpg"), b"train2")
    _write_image(str(val_dir / "vid2_frame001.png"), b"val2")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED.*vid2_frame001"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_class_mismatch(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "helmet"},  # wrong class name for id 1
        }, f)

    with pytest.raises(ValueError, match="Class mismatch!"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_invalid_label(tmp_path):
    # Use a label file with a class ID that does not exist in the class map
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Create a dummy image and a label file referencing class ID 99
    img_path = train_dir / "img1.jpg"
    _write_image(str(img_path), b"img1")
    label_path = train_dir / "img1.txt"
    label_path.write_text("99 0.5 0.5 0.2 0.2\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="Invalid class ID"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_invalid_bbox_range(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    img_path = train_dir / "img2.jpg"
    _write_image(str(img_path), b"img2")
    # BBox coordinates outside [0,1] range
    label_path = train_dir / "img2.txt"
    label_path.write_text("0 1.2 0.5 0.4 0.4\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="bbox.*out of range"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_zero_size_bbox(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    img_path = train_dir / "img3.jpg"
    _write_image(str(img_path), b"img3")
    # Zero‑size bbox (width = 0)
    label_path = train_dir / "img3.txt"
    label_path.write_text("0 0.5 0.5 0 0.2\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="zero‑size bbox"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_duplicate_bbox(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    img_path = train_dir / "img4.jpg"
    _write_image(str(img_path), b"img4")
    # Two identical bboxes on the same image
    label_path = train_dir / "img4.txt"
    label_path.write_text("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="duplicate bbox"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_duplicate_image(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Two identical image files (same bytes)
    img_bytes = b"duplicate_image_content"
    img1 = train_dir / "dup1.jpg"
    img2 = train_dir / "dup2.jpg"
    _write_image(str(img1), img_bytes)
    _write_image(str(img2), img_bytes)

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="duplicate image"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_class_imbalance(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Create many images of class 0 and few of class 1
    for i in range(20):
        img = train_dir / f"p{i}.jpg"
        _write_image(str(img), f"p{i}".encode())
        (train_dir / f"p{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    for i in range(2):
        img = train_dir / f"h{i}.jpg"
        _write_image(str(img), f"h{i}".encode())
        (train_dir / f"h{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError, match="class imbalance"):
        validate_dataset(str(data_yaml))

def test_validate_dataset_collects_multiple_label_errors(tmp_path):
    train_dir = tmp_path / "images/train"
    val_dir = tmp_path / "images/val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Create a few distinct errors: invalid class ID, zero‑size bbox, duplicate bbox
    img = train_dir / "bad.jpg"
    _write_image(str(img), b"bad")
    label_path = train_dir / "bad.txt"
    label_path.write_text("99 0.5 0.5 0.2 0.2\n0 0.5 0.5 0 0.2\n0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")

    data_yaml = tmp_path / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.dump({
            "path": str(tmp_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"},
        }, f)

    with pytest.raises(ValueError) as exc:
        validate_dataset(str(data_yaml))
    msg = str(exc.value)
    assert "Invalid class ID" in msg
    assert "zero‑size bbox" in msg
    assert "duplicate bbox" in msg
