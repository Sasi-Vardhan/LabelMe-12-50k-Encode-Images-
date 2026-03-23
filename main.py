# ===================== IMPORTS ===================== #
import os
import numpy as np
import pandas as pd
from PIL import Image

# ===================== PATHS ===================== #
DATA_DIR = "/Users/sasivardhanvemuri/Documents/SeekRight/imageClassification/Kaggel/input/LabelMe-12-50k"

TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

TRAIN_ANNOT_PATH = os.path.join(TRAIN_DIR, "annotation.txt")
TEST_ANNOT_PATH = os.path.join(TEST_DIR, "annotation.txt")
CLASSES_TXT_PATH = os.path.join(DATA_DIR, "classes.txt")

# ===================== LOAD CLASSES ===================== #
with open(CLASSES_TXT_PATH) as f:
    class_map_s2i = {line.strip(): i for i, line in enumerate(f) if line.strip()}

class_map_i2s = {v: k for k, v in class_map_s2i.items()}
NUM_CLASSES = len(class_map_s2i)

print("Classes:", NUM_CLASSES)

# ===================== BUILD LOOKUP ===================== #
def build_lookup(base_dir):
    lookup = {}
    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)

        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):
            if file.endswith(".jpg"):
                img_id = file.replace(".jpg", "")
                lookup[img_id] = os.path.join(folder_path, file)

    return lookup

print("Building lookup...")
train_lookup = build_lookup(TRAIN_DIR)
test_lookup = build_lookup(TEST_DIR)

print("Train images:", len(train_lookup))
print("Test images:", len(test_lookup))

# ===================== LOAD ANNOTATIONS ===================== #
def load_metadata(annot_path, lookup):
    data = []

    with open(annot_path) as f:
        annots = [line.strip().split() for line in f]

    for ann in annots:
        img_id = ann[0].zfill(6)

        if img_id not in lookup:
            continue

        values = [float(x) for x in ann[1:]]

        if max(values) <= 0:
            continue

        label = np.argmax(values)

        data.append((lookup[img_id], label))

    return pd.DataFrame(data, columns=["img_path", "label"])

train_df = load_metadata(TRAIN_ANNOT_PATH, train_lookup)
test_df = load_metadata(TEST_ANNOT_PATH, test_lookup)

print("Train size:", len(train_df))
print("Test size:", len(test_df))

# ===================== IMAGE LOADER ===================== #
def load_image(path, size=(224, 224)):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize(size)
            return np.array(img) / 255.0
    except:
        return None

# ===================== CHUNK GENERATOR ===================== #
def chunk_generator(df, chunk_size=64):
    for i in range(0, len(df), chunk_size):
        chunk = df.iloc[i:i+chunk_size]

        images = []
        labels = []

        for _, row in chunk.iterrows():
            img = load_image(row["img_path"])
            if img is not None:
                images.append(img)
                labels.append(row["label"])

        if len(images) == 0:
            continue

        yield np.array(images), np.array(labels)

# ===================== EXAMPLE USAGE ===================== #

# Just testing chunk loading
for X_batch, y_batch in chunk_generator(train_df, chunk_size=32):
    print("Batch shape:", X_batch.shape, y_batch.shape)
    break