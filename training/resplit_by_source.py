import os, glob, yaml, shutil, random

def load_data_yaml(path='training/data.yaml'):
    with open(path) as f:
        return yaml.safe_load(f)

def get_prefix(file_name):
    base = os.path.splitext(file_name)[0]
    parts = base.rsplit('_', 1)
    return parts[0] if len(parts) > 1 else base

def collect_files(root_dir, img_sub, lbl_sub):
    img_dir = os.path.join(root_dir, img_sub)
    lbl_dir = os.path.join(root_dir, lbl_sub)
    img_files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(img_dir, '*.*'))
                       if os.path.splitext(p)[1].lower() in {'.jpg', '.jpeg', '.png'}])
    lbl_files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(lbl_dir, '*.txt'))])
    # ensure matching pairs exist
    return img_files, lbl_files

def group_by_source(img_files):
    groups = {}
    for f in img_files:
        prefix = get_prefix(f)
        groups.setdefault(prefix, []).append(f)
    return groups

def split_groups(groups, train_ratio=0.85, seed=42):
    random.seed(seed)
    prefixes = list(groups.keys())
    random.shuffle(prefixes)
    split_idx = int(len(prefixes) * train_ratio)
    train_prefixes = set(prefixes[:split_idx])
    val_prefixes = set(prefixes[split_idx:])
    train_files = []
    val_files = []
    for p, files in groups.items():
        if p in train_prefixes:
            train_files.extend(files)
        else:
            val_files.extend(files)
    return train_files, val_files

def copy_split(src_root, dst_root, img_sub, lbl_sub, files):
    for img in files:
        src_img = os.path.join(src_root, img_sub, img)
        src_lbl = os.path.join(src_root, lbl_sub, os.path.splitext(img)[0] + '.txt')
        dst_img_dir = os.path.join(dst_root, img_sub)
        dst_lbl_dir = os.path.join(dst_root, lbl_sub)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)
        shutil.copy2(src_img, dst_img_dir)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl_dir)

def main():
    data = load_data_yaml()
    root = data.get('path')
    train_sub = data.get('train', 'images/train')
    val_sub = data.get('val', 'images/val')
    test_sub = data.get('test')
    src_root = os.path.abspath(root)
    # Collect training images from the specified train subdirectory
    train_img_dir = os.path.join(src_root, train_sub)
    img_files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(train_img_dir, '*.*'))
                       if os.path.splitext(p)[1].lower() in {'.jpg', '.jpeg', '.png'}])
    # Group by source prefix
    groups = group_by_source(img_files)
    total_groups = len(groups)
    train_files, val_files = split_groups(groups)
    # Destination root for split dataset
    dst_root = os.path.abspath(os.path.join(os.path.dirname(src_root), 'ppe_dataset_split'))
    # Copy split files (images and matching labels) to new layout
    copy_split(src_root, dst_root, train_sub, train_sub.replace('images', 'labels'), train_files)
    # Copy val split files (source images are from train_sub, but placed under val_sub)
    for img in val_files:
        src_img = os.path.join(src_root, train_sub, img)
        src_lbl = os.path.join(src_root, train_sub.replace('images','labels'), os.path.splitext(img)[0] + '.txt')
        dst_img_dir = os.path.join(dst_root, val_sub)
        dst_lbl_dir = os.path.join(dst_root, val_sub.replace('images','labels'))
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)
        shutil.copy2(src_img, dst_img_dir)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl_dir)
    # If a test split exists, copy it unchanged
    if test_sub:
        test_img_dir = os.path.join(src_root, test_sub)
        test_imgs = sorted([os.path.basename(p) for p in glob.glob(os.path.join(test_img_dir, '*.*'))
                            if os.path.splitext(p)[1].lower() in {'.jpg', '.jpeg', '.png'}])
        copy_split(src_root, dst_root, test_sub, test_sub.replace('images', 'labels'), test_imgs)
    print(f"Total groups: {total_groups}")
    print(f"Images in train split: {len(train_files)}")
    print(f"Images in val split: {len(val_files)}")
    data = load_data_yaml()
    root = data.get('path')
    train_sub = data.get('train', 'images/train')
    val_sub = data.get('val', 'images/val')
    test_sub = data.get('test')
    # Resolve absolute paths
    src_root = os.path.abspath(root)
    # Collect training images
    train_img_files, _ = collect_files(src_root, os.path.dirname(train_sub), os.path.dirname(train_sub).replace('images', 'labels'))
    # Group by source prefix
    groups = group_by_source(train_img_files)
    total_groups = len(groups)
    train_files, val_files = split_groups(groups)
    # Destination root
    dst_root = os.path.abspath(os.path.join(os.path.dirname(root), 'ppe_dataset_split'))
    # Copy files
    copy_split(src_root, dst_root, 'images/train', 'labels/train', train_files)
    copy_split(src_root, dst_root, 'images/val', 'labels/val', val_files)
    # If test exists, simply copy it unchanged
    if test_sub:
        test_img_sub = test_sub
        test_lbl_sub = test_sub.replace('images', 'labels')
        test_img_files, _ = collect_files(src_root, os.path.dirname(test_img_sub), os.path.dirname(test_img_sub).replace('images', 'labels'))
        copy_split(src_root, dst_root, 'images/test', 'labels/test', test_img_files)
    print(f"Total groups: {total_groups}")
    print(f"Images in train split: {len(train_files)}")
    print(f"Images in val split: {len(val_files)}")

if __name__ == '__main__':
    main()
