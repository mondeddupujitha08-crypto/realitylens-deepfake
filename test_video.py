import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "deepfake_model.h5"
IMG_SIZE = 128

model = load_model(MODEL_PATH)

def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

video_path = "videos/test_video.mp4"
cap = cv2.VideoCapture(video_path)

predictions = []
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % 15 == 0:  # take every 15th frame
        img = preprocess(frame)
        pred = model.predict(img)[0][0]
        predictions.append(pred)

    frame_count += 1

cap.release()

avg_pred = np.mean(predictions)

if avg_pred > 0.5:
    print("🔴 FAKE VIDEO")
else:
    print("🟢 REAL VIDEO")

print(f"Confidence: {avg_pred*100:.2f}%")