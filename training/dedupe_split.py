"""
Deduplicate ppe_dataset_split by SHA-256.
Moves duplicate image+label files to ppe_dataset_split_quarantine.
Keeps the first file (sorted by name) in each duplicate group.
Cross-split duplicates: keep train copy, quarantine val copy.
If labels within a group differ in content, do NOT move; list in dedupe_conflicts.txt.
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


def label_content(img: Path, split: str) -> bytes:
    lbl = label_for(img, split)
    return lbl.read_bytes() if lbl.exists() else b""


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
    """Return dict: sha256 -> list of (img_path, split)"""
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


# Collect per-split, then merge
train_map = collect("train")
val_map = collect("val")

# Merge: sha256 -> list[(img, split)]
combined = defaultdict(list)
for h, files in train_map.items():
    combined[h].extend(files)
for h, files in val_map.items():
    combined[h].extend(files)

groups_found = 0
files_quarantined = 0
cross_split_count = 0
conflicts = []

for digest, files in combined.items():
    if len(files) < 2:
        continue
    groups_found += 1

    splits_present = {s for _, s in files}
    is_cross = len(splits_present) > 1

    # Sort: train files first (keep train), then by name
    files_sorted = sorted(files, key=lambda x: (0 if x[1] == "train" else 1, x[0].name))
    keeper_img, keeper_split = files_sorted[0]
    keeper_lbl_content = label_content(keeper_img, keeper_split)

    # Check label consistency across group
    conflict = False
    for img, split in files_sorted[1:]:
        if label_content(img, split) != keeper_lbl_content:
            conflict = True
            conflicts.append(
                f"CONFLICT digest={digest[:12]} keeper={keeper_img.name} "
                f"duplicate={img.name} (split={split}) — labels differ"
            )
            break

    if conflict:
        continue

    for img, split in files_sorted[1:]:
        quarantine_file(img, split)
        files_quarantined += 1
        if is_cross:
            cross_split_count += 1
            print(f"CROSS-SPLIT duplicate quarantined: {img.name} ({split}) → kept {keeper_img.name} (train)")

print(f"\nGroups found (>=2 identical images): {groups_found}")
print(f"Files quarantined: {files_quarantined}")
print(f"Cross-split duplicates quarantined: {cross_split_count}")
print(f"Conflict groups (labels differ, NOT quarantined): {len(conflicts)}")

if conflicts:
    CONFLICTS_FILE.write_text("\n".join(conflicts))
    print(f"Conflicts written to {CONFLICTS_FILE}")
else:
    print("No label conflicts.")
