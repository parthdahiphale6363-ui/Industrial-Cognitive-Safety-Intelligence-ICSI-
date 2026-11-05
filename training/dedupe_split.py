"""
Deduplicate ppe_dataset_split by SHA-256 and label merging.
"""
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("..") / "datasets" / "ppe_dataset_split"
QUA = Path("..") / "datasets" / "ppe_dataset_split_quarantine"
CONFLICTS_FILE = Path("dedupe_conflicts.txt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def label_for(img: Path, split: str) -> Path:
    return SRC / "labels" / split / (img.stem + ".txt")


def parse_boxes(lbl_path: Path):
    if not lbl_path.exists():
        return []
    boxes = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
                except ValueError:
                    pass
    return boxes


def box_iou(b1, b2) -> float:
    # b = (cls, x, y, w, h)
    x1_min, y1_min = b1[1] - b1[3] / 2, b1[2] - b1[4] / 2
    x1_max, y1_max = b1[1] + b1[3] / 2, b1[2] + b1[4] / 2
    x2_min, y2_min = b2[1] - b2[3] / 2, b2[2] - b2[4] / 2
    x2_max, y2_max = b2[1] + b2[3] / 2, b2[2] + b2[4] / 2

    xi_min, yi_min = max(x1_min, x2_min), max(y1_min, y2_min)
    xi_max, yi_max = min(x1_max, x2_max), min(y1_max, y2_max)

    inter = max(0.0, xi_max - xi_min) * max(0.0, yi_max - yi_min)
    union = (b1[3] * b1[4]) + (b2[3] * b2[4]) - inter
    return inter / union if union > 0 else 0.0


def quarantine_file(img: Path, split: str):
    dst_img = QUA / split / "images"
    dst_lbl = QUA / split / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    shutil.move(str(img), dst_img / img.name)
    lbl = label_for(img, split)
    if lbl.exists():
        shutil.move(str(lbl), dst_lbl / lbl.name)


def collect(split: str) -> dict:
    d = SRC / "images" / split
    result = defaultdict(list)
    if not d.exists():
        return result
    for img in sorted(d.iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if img.stat().st_size == 0:
            continue
        result[sha256(img)].append((img, split))
    return result


def main():
    # 1. Count class 0 and 8 frequencies across the split
    c0_count = 0
    c8_count = 0
    for s in ("train", "val"):
        lbl_dir = SRC / "labels" / s
        if lbl_dir.exists():
            for p in lbl_dir.glob("*.txt"):
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            if parts[0] == "0":
                                c0_count += 1
                            elif parts[0] == "8":
                                c8_count += 1
    print(f"Class 0 count: {c0_count}, Class 8 count: {c8_count}")
    chosen_c0_c8 = 0 if c0_count >= c8_count else 8

    train_map = collect("train")
    val_map = collect("val")

    combined = defaultdict(list)
    for h, files in train_map.items():
        combined[h].extend(files)
    for h, files in val_map.items():
        combined[h].extend(files)

    groups_merged = 0
    files_quarantined = 0
    groups_manual = 0
    conflicts_log = []

    for digest, files in combined.items():
        if len(files) < 2:
            continue

        # Sort files by name so keeper is deterministic
        files_sorted = sorted(files, key=lambda x: (0 if x[1] == "train" else 1, x[0].name))

        items = []
        for img, split in files_sorted:
            lbl = label_for(img, split)
            boxes = parse_boxes(lbl)
            items.append({
                "img": img,
                "split": split,
                "boxes": boxes,
                "lbl": lbl,
            })

        # Step A: Quarantine any copy whose boxes are a strict subset of another copy's boxes
        # Check iteratively if any item is a subset of another
        # Sort items descending by number of boxes
        items_by_size = sorted(items, key=lambda x: len(x["boxes"]), reverse=True)
        active_items = list(items_by_size)
        i = 0
        while i < len(active_items):
            curr = active_items[i]
            curr_set = set(curr["boxes"])
            # check if any other item in active_items has a superset of curr_set
            is_subset_of_another = False
            for j, other in enumerate(active_items):
                if i != j:
                    other_set = set(other["boxes"])
                    if curr_set.issubset(other_set):
                        # If identical sets, keep the one with higher priority (train, then sorted name)
                        if curr_set == other_set:
                            # If curr has lower priority than other, curr is quarantined
                            curr_prio = (0 if curr["split"] == "train" else 1, curr["img"].name)
                            other_prio = (0 if other["split"] == "train" else 1, other["img"].name)
                            if curr_prio > other_prio:
                                is_subset_of_another = True
                                break
                        else:
                            is_subset_of_another = True
                            break
            if is_subset_of_another:
                quarantine_file(curr["img"], curr["split"])
                files_quarantined += 1
                active_items.pop(i)
            else:
                i += 1

        if len(active_items) <= 1:
            groups_merged += 1
            continue

        # Step B: For the rest, build merged label
        # 1. Coordinate -> classes mapping
        by_coord = defaultdict(list)
        for it in active_items:
            for b in it["boxes"]:
                by_coord[(b[1], b[2], b[3], b[4])].append(b[0])

        merged_boxes = []
        for coord, classes in by_coord.items():
            uniq_cls = set(classes)
            if uniq_cls == {0, 8}:
                merged_boxes.append((chosen_c0_c8, coord[0], coord[1], coord[2], coord[3]))
            else:
                for c in uniq_cls:
                    merged_boxes.append((c, coord[0], coord[1], coord[2], coord[3]))

        # Step C: Check if two boxes of the same class overlap with IoU > 0.5 but different coordinates
        has_iou_conflict = False
        conflict_details = []
        for idx1 in range(len(merged_boxes)):
            for idx2 in range(idx1 + 1, len(merged_boxes)):
                b1, b2 = merged_boxes[idx1], merged_boxes[idx2]
                if b1[0] == b2[0]:
                    if (b1[1], b1[2], b1[3], b1[4]) != (b2[1], b2[2], b2[3], b2[4]):
                        iou = box_iou(b1, b2)
                        if iou > 0.5:
                            has_iou_conflict = True
                            conflict_details.append(f"Box1={b1} Box2={b2} IoU={iou:.4f}")

        if has_iou_conflict:
            groups_manual += 1
            log_entry = [f"=== IoU Conflict Group: sha256={digest} ==="]
            log_entry.extend(conflict_details)
            for it in active_items:
                raw_content = it["lbl"].read_text(encoding="utf-8").strip() if it["lbl"].exists() else ""
                log_entry.append(f"File: {it['img'].name} ({it['split']}):\n{raw_content}")
            log_entry.append("")
            conflicts_log.append("\n".join(log_entry))
            continue

        # Step D: Keep first file (sorted by name), move other copies to quarantine
        active_sorted = sorted(active_items, key=lambda x: (0 if x["split"] == "train" else 1, x["img"].name))
        keeper = active_sorted[0]
        others = active_sorted[1:]

        # Before overwriting keeper label, copy original to quarantine as <name>.orig.txt
        dst_lbl_dir = QUA / keeper["split"] / "labels"
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        orig_backup = dst_lbl_dir / (keeper["lbl"].stem + ".orig.txt")
        if keeper["lbl"].exists():
            shutil.copy2(str(keeper["lbl"]), str(orig_backup))

        # Write merged label to keeper
        with open(keeper["lbl"], "w", encoding="utf-8") as f:
            for b in merged_boxes:
                f.write(f"{b[0]} {b[1]} {b[2]} {b[3]} {b[4]}\n")

        # Move other copies to quarantine
        for other in others:
            quarantine_file(other["img"], other["split"])
            files_quarantined += 1

        groups_merged += 1

    print(f"groups merged: {groups_merged}")
    print(f"files quarantined: {files_quarantined}")
    print(f"groups left for manual review: {groups_manual}")

    if conflicts_log:
        CONFLICTS_FILE.write_text("\n".join(conflicts_log), encoding="utf-8")
    else:
        if CONFLICTS_FILE.exists():
            CONFLICTS_FILE.unlink()


if __name__ == "__main__":
    main()
