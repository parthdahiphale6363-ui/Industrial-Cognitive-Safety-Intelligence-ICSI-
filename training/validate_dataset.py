import os
import glob
import yaml
from collections import defaultdict

def validate_dataset(data_yaml_path="training/data.yaml"):
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"data.yaml not found at {data_yaml_path}")
        
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
    dataset_root = data.get("path", ".")
    train_img_dir = os.path.join(dataset_root, data.get("train", "images/train"))
    val_img_dir = os.path.join(dataset_root, data.get("val", "images/val"))
    
    # 1. Verify class definitions
    expected_classes = {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"}
    actual_classes = data.get("names", {})
    for k, v in expected_classes.items():
        if actual_classes.get(k) != v:
            raise ValueError(f"Class mismatch! Expected {k}:{v}, got {k}:{actual_classes.get(k)}")
            
    print("Class configuration is valid.")
    
    # 2. Check for dataset existence (warning if absent)
    if not os.path.exists(train_img_dir) or not os.path.exists(val_img_dir):
        print("WARNING: Dataset directories not found. (Expected if just validating schema before download).")
        return
        
    # 3. Check for Train/Val video leakage
    # Assume filenames follow a pattern like: "videoA_frame001.jpg"
    # We group by the prefix before the last underscore.
    
    def get_video_prefixes(img_dir):
        files = glob.glob(os.path.join(img_dir, "*.*"))
        prefixes = set()
        for f in files:
            basename = os.path.basename(f)
            # Find the prefix before the frame number
            parts = basename.rsplit("_", 1)
            if len(parts) > 1:
                prefixes.add(parts[0])
            else:
                prefixes.add(basename.split(".")[0])
        return prefixes
        
    train_prefixes = get_video_prefixes(train_img_dir)
    val_prefixes = get_video_prefixes(val_img_dir)
    
    leakage = train_prefixes.intersection(val_prefixes)
    if leakage:
        raise ValueError(f"DATA LEAKAGE DETECTED: The following video prefixes appear in both train and val: {leakage}")
        
    print("Dataset validation passed. No train/val leakage detected.")

if __name__ == "__main__":
    validate_dataset()
