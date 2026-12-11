import os, glob, yaml

data_yaml_path = os.path.abspath('training/data.yaml')
with open(data_yaml_path) as f:
    data = yaml.safe_load(f)
root = data.get('path', '.')
train_dir = os.path.join(root, data.get('train', 'images/train'))
val_dir = os.path.join(root, data.get('val', 'images/val'))

def get_prefixes(dir_path):
    files = glob.glob(os.path.join(dir_path, '*.*'))
    prefixes = {}
    for f in files:
        basename = os.path.basename(f)
        parts = basename.rsplit('_', 1)
        prefix = parts[0] if len(parts) > 1 else os.path.splitext(basename)[0]
        prefixes.setdefault(prefix, []).append(basename)
    return prefixes

train_pre = get_prefixes(train_dir)
val_pre = get_prefixes(val_dir)
leak = {p: (train_pre[p], val_pre[p]) for p in set(train_pre) & set(val_pre)}
details = []
for p, (tlist, vlist) in leak.items():
    details.append(f"{p}: {', '.join(tlist + vlist)}")
report_path = os.path.abspath('leakage_report.txt')
with open(report_path, 'w') as out:
    out.write('\n'.join(details))
# Print first 5 and total count
print('\n'.join(details[:5]))
print('TOTAL:', len(details))

