import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 128
model = load_model("deepfake_model.h5")

img_path = "test.jpg"   # image must be in DEEPFAKE main folder
img = cv2.imread(img_path)

if img is None:
    print("❌ test.jpg not found")
    exit()

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

prediction = model.predict(img)[0][0]

if prediction > 0.5:
    print("🟥 Deepfake Image Detected")
else:
    print("🟩 Real Image Detected")

print("Confidence:", round(prediction * 100, 2), "%")