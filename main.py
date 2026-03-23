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

NUM_CLASSES = len(class_map_s2i)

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

train_lookup = build_lookup(TRAIN_DIR)

# ===================== LOAD METADATA ===================== #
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

# ===================== IMAGE LOADER ===================== #
def load_image(path, size=(224, 224)):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize(size)
            return np.array(img, dtype=np.float32) / 255.0
    except:
        return None

# ===================== CHUNK PROCESSING ===================== #
def process_in_chunks(df, chunk_size=200):
    final_chunks = []

    for i in range(0, len(df), chunk_size):
        print(f"Processing chunk {i}...")

        chunk = df.iloc[i:i+chunk_size].copy()

        images = []

        for path in chunk["img_path"]:
            img = load_image(path)
            images.append(img)

        chunk["image_data"] = images

        # remove bad images
        chunk = chunk[chunk["image_data"].notnull()]

        final_chunks.append(chunk)

    return pd.concat(final_chunks, ignore_index=True)

# ===================== RUN ===================== #
# train_df = process_in_chunks(train_df, chunk_size=200)

# print("\nFinal DF shape:", train_df.shape)
# print(train_df.head())
