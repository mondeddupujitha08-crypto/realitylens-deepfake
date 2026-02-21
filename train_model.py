import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input

# -----------------------------
# CONFIG
# -----------------------------
IMG_SIZE = 128
DATASET_PATH = "dataset"   # folder name
CATEGORIES = ["real", "fake"]

# -----------------------------
# LOAD DATA
# -----------------------------
data = []
labels = []

for label, category in enumerate(CATEGORIES):
    folder_path = os.path.join(DATASET_PATH, category)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        data.append(img)
        labels.append(label)

# -----------------------------
# CONVERT TO NUMPY
# -----------------------------
X = np.array(data, dtype="float32") / 255.0
y = np.array(labels)

print("Total images:", len(X))
print("Labels:", y)

# -----------------------------
# MODEL
# -----------------------------
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(64, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# TRAIN
# -----------------------------
model.fit(X, y, epochs=10)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("deepfake_model.h5")
print("✅ Model saved as deepfake_model.h5")