import os
import shutil
import random

random.seed(42)

SRC = "data_real/train"
DST_TRAIN = "data_real_split/train"
DST_VAL = "data_real_split/val"
VAL_RATIO = 0.2

for label in ["cats", "dogs"]:
    src_dir = os.path.join(SRC, label)
    files = [f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(files)

    n_val = int(len(files) * VAL_RATIO)
    val_files = files[:n_val]
    train_files = files[n_val:]

    train_dir = os.path.join(DST_TRAIN, label)
    val_dir = os.path.join(DST_VAL, label)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for f in train_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(train_dir, f))
    for f in val_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(val_dir, f))

    print(f"{label}: {len(train_files)} train, {len(val_files)} val")

print("Split complete. Data ready in data_real_split/")