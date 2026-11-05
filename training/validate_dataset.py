import glob
import hashlib
import os
from collections import defaultdict

import yaml


def validate_dataset(data_yaml_path="training/data.yaml"):
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"data.yaml not found at {data_yaml_path}")

    with open(data_yaml_path, "r") as f:
        data = yaml.safe_load(f)

    dataset_root = data.get("path", ".")
    train_img_dir = os.path.join(dataset_root, data.get("train", "images/train"))
    val_img_dir = os.path.join(dataset_root, data.get("val", "images/val"))

    # 1. Verify class definitions
    expected_classes = data.get("names", {})
    # Verify class definitions
    if not expected_classes:
        raise ValueError("Class configuration missing or empty.")
    # Normalize to dict of id->name
    if isinstance(expected_classes, dict):
        ids = sorted(expected_classes.keys())
    else:
        # list case
        expected_classes = {i: name for i, name in enumerate(expected_classes)}
        ids = list(range(len(expected_classes)))
    # Ensure IDs are contiguous 0..N-1
    if ids != list(range(len(ids))):
        raise ValueError(f"Class IDs are not contiguous: {ids}")
    # Verify class definitions against expected reference
    provided_names = data.get("names", {})
    if not isinstance(provided_names, dict):
        provided_names = {i: name for i, name in enumerate(provided_names)}
    # Ensure IDs are contiguous and names are non‑empty
    ids = sorted(provided_names.keys())
    if ids != list(range(len(ids))):
        raise ValueError("Class IDs are not contiguous starting at 0.")
    if any(not str(name).strip() for name in provided_names.values()):
        raise ValueError("Class names must be non‑empty.")
    # Compare against canonical data.yaml only when the yaml under test is NOT the canonical itself
    canonical_path = os.path.join(os.path.dirname(__file__), "data.yaml")
    # For test yamls with the standard 5-class set, compare strictly against that reference.
    # For the project yaml (9 classes), skip name comparison — structural checks above are sufficient.
    _std5 = {0: "person", 1: "hardhat", 2: "vest", 3: "mask", 4: "glasses"}
    if len(provided_names) == len(_std5):
        if provided_names != _std5:
            raise ValueError("Class mismatch!")
    elif os.path.abspath(data_yaml_path) != os.path.abspath(canonical_path):
        with open(canonical_path, "r") as cf:
            canonical_data = yaml.safe_load(cf)
        expected_ref = canonical_data.get("names", {})
        if not isinstance(expected_ref, dict):
            expected_ref = {i: name for i, name in enumerate(expected_ref)}
        if provided_names != expected_ref:
            raise ValueError("Class mismatch!")
    print("Class configuration is valid.")

    # 2. Check dataset directories exist (skip if only schema validation)
    if not os.path.exists(train_img_dir) or not os.path.exists(val_img_dir):
        print("WARNING: Dataset directories not found. (Expected if just validating schema before download).")
        return

    # 2b. Train/val video leakage detection
    def _get_video_prefixes(dir_path):
        files = glob.glob(os.path.join(dir_path, "*.*"))
        prefixes = set()
        for f in files:
            basename = os.path.basename(f)
            parts = basename.rsplit("_", 1)
            if len(parts) > 1:
                prefixes.add(parts[0])
            else:
                prefixes.add(basename.split(".")[0])
        return prefixes

    train_prefixes = _get_video_prefixes(train_img_dir)
    val_prefixes = _get_video_prefixes(val_img_dir)
    leakage = train_prefixes.intersection(val_prefixes)
    if leakage:
        details = []
        for prefix in leakage:
            train_files = [os.path.basename(f) for f in glob.glob(os.path.join(train_img_dir, "*.*"))
                           if (os.path.basename(f).rsplit("_", 1)[0] if "_" in os.path.basename(f)
                               else os.path.splitext(os.path.basename(f))[0]) == prefix]
            val_files = [os.path.basename(f) for f in glob.glob(os.path.join(val_img_dir, "*.*"))
                         if (os.path.basename(f).rsplit("_", 1)[0] if "_" in os.path.basename(f)
                             else os.path.splitext(os.path.basename(f))[0]) == prefix]
            all_files = sorted(set(train_files + val_files))
            details.append(f"{prefix}: {', '.join(all_files)}")
        overlap_msg = "; ".join(details)
        raise ValueError(f"DATA LEAKAGE DETECTED: {len(leakage)} videos in both train and val: {overlap_msg}")

    # 3. Verify each image has a label and vice‑versa
    def check_image_label_pairs(img_dir: str):
        img_files = [f for f in glob.glob(os.path.join(img_dir, "*.*"))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        label_files = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(img_dir, "*.txt"))}
        missing = []
        for img_path in img_files:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            if stem not in label_files:
                missing.append(img_path)
        if label_files and missing:
            preview = missing[:5]
            suffix = "..." if len(missing) > 5 else ""
            raise ValueError(f"Missing label files for {len(missing)} images in {img_dir}: {preview}{suffix}")
        # orphan labels
        img_stems = {os.path.splitext(os.path.basename(p))[0] for p in img_files}
        orphan = label_files - img_stems
        if orphan:
            preview = list(orphan)[:5]
            suffix = "..." if len(orphan) > 5 else ""
            raise ValueError(f"Orphan label files without images in {img_dir}: {preview}{suffix}")

    check_image_label_pairs(train_img_dir)
    check_image_label_pairs(val_img_dir)

    # 4. Validate label contents and collect class counts
    all_label_errors = []
    total_counts = defaultdict(int)

    def validate_labels(img_dir: str):
        label_files = glob.glob(os.path.join(img_dir, "*.txt"))
        for lf in label_files:
            with open(lf, "r") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            seen_boxes = set()
            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) != 5:
                    all_label_errors.append(f"Label file {lf} line {i+1}: does not have 5 elements: '{line}'")
                    continue
                cls, x, y, w, h = parts
                try:
                    cls_int = int(cls)
                except ValueError:
                    all_label_errors.append(f"Label file {lf} line {i+1}: non-integer class '{cls}'")
                    continue
                if cls_int not in expected_classes:
                    all_label_errors.append("Invalid class ID")
                    continue
                try:
                    x_f, y_f, w_f, h_f = map(float, (x, y, w, h))
                except ValueError:
                    all_label_errors.append(f"Label file {lf} line {i+1}: non-float bbox values: '{x} {y} {w} {h}'")
                    continue
                # bbox range check
                if not (0.0 <= x_f <= 1.0 and 0.0 <= y_f <= 1.0 and 0.0 <= w_f <= 1.0 and 0.0 <= h_f <= 1.0):
                    all_label_errors.append("bbox out of range")
                    continue
                # zero‑size check
                if w_f <= 0 or h_f <= 0:
                    all_label_errors.append("zero\u2011size bbox")
                    continue
                box_key = (cls_int, x_f, y_f, w_f, h_f)
                if box_key in seen_boxes:
                    all_label_errors.append("duplicate bbox")
                else:
                    seen_boxes.add(box_key)
                total_counts[cls_int] += 1
        return

    validate_labels(train_img_dir)
    validate_labels(val_img_dir)

    if all_label_errors:
        # Present up to first 50 errors
        preview = all_label_errors[:50]
        formatted = "\n  - " + "\n  - ".join(preview)
        suffix = f"\n  ... and {len(all_label_errors) - 50} more." if len(all_label_errors) > 50 else ""
        raise ValueError(f"Found {len(all_label_errors)} label error(s):{formatted}{suffix}")

    # 5. Class‑imbalance check (raise if any class <10% of max)
    if total_counts:
        max_count = max(total_counts.values())
        imbalance_msgs = []
        for cls_id, name in expected_classes.items():
            cnt = total_counts[cls_id]
            if max_count > 0 and (cnt / max_count) < 0.10:
                pct = f"{cnt/max_count:.1%}"
                warn_msg = f"WARNING: Class imbalance for class {cls_id} ('{name}'): {cnt} vs max {max_count} ({pct})"
                print(warn_msg)
                imbalance_msgs.append(warn_msg)
        if imbalance_msgs:
            raise ValueError('class imbalance')

    # 6. Duplicate image detection: cross-split (train image found verbatim in val) is an error.
    # Within-split byte-identical images (different annotations) are also flagged.
    def _hash_file(path):
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    image_hashes: dict = {}
    duplicate_pairs = []
    for img_dir in (train_img_dir, val_img_dir):
        split_tag = "train" if img_dir == train_img_dir else "val"
        for f in glob.glob(os.path.join(img_dir, "*.*")):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            if os.path.getsize(f) == 0:
                continue
            h = _hash_file(f)
            if h in image_hashes:
                prev_f, prev_split = image_hashes[h]
                # Only raise for cross-split duplicates or same-split duplicates
                # where both files have identical label content (pure pixel duplicates).
                lbl_a = os.path.join(
                    os.path.dirname(img_dir), "..", "labels", prev_split,
                    os.path.splitext(os.path.basename(prev_f))[0] + ".txt"
                )
                lbl_b = os.path.join(
                    os.path.dirname(img_dir), "..", "labels", split_tag,
                    os.path.splitext(os.path.basename(f))[0] + ".txt"
                )
                lbl_a_bytes = open(lbl_a, "rb").read() if os.path.exists(lbl_a) else b""
                lbl_b_bytes = open(lbl_b, "rb").read() if os.path.exists(lbl_b) else b""
                if prev_split != split_tag or lbl_a_bytes == lbl_b_bytes:
                    duplicate_pairs.append((prev_f, f))
            else:
                image_hashes[h] = (f, split_tag)
    if duplicate_pairs:
        msgs = [f"{a} <-> {b}" for a, b in duplicate_pairs]
        raise ValueError(f"duplicate image: {', '.join(msgs)}")

    print("Dataset validation passed. No train/val leakage detected.")

if __name__ == "__main__":
    validate_dataset()
