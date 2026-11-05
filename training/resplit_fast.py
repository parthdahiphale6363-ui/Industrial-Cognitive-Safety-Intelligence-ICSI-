import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("..") / "datasets" / "ppe_dataset"
DST = Path("..") / "datasets" / "ppe_dataset_split"
VAL_FRAC, SEED = 0.15, 42
pat = re.compile(r"^(.*?)_(jpg|jpeg|png)\.rf\.")
groups = defaultdict(list)
for split in ("train", "val", "valid", "test"):
    d = SRC / "images" / split
    if not d.exists():
        continue
    for img in d.iterdir():
        if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
            m = pat.match(img.name)
            key = m.group(1) if m else img.stem
            lbl = SRC / "labels" / split / (img.stem + ".txt")
            groups[key].append((img, lbl))
keys = sorted(groups)
random.Random(SEED).shuffle(keys)
n_val = int(len(keys) * VAL_FRAC)
parts = {"val": keys[:n_val], "train": keys[n_val:]}
for part, ks in parts.items():
    (DST / "images" / part).mkdir(parents=True, exist_ok=True)
    (DST / "labels" / part).mkdir(parents=True, exist_ok=True)
    count = 0
    for k in ks:
        for img, lbl in groups[k]:
            shutil.copy2(img, DST / "images" / part / img.name)
            if lbl.exists():
                shutil.copy2(lbl, DST / "labels" / part / lbl.name)
            count += 1
    print(f"{part}: {len(ks)} source photos, {count} images")
print(f"Total source photos: {len(keys)}")

