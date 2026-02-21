import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import tempfile
import base64

# ================= CONFIG =================
IMG_SIZE = 128
THRESHOLD = 0.5
model = load_model("deepfake_model.h5")

# ================= BACKGROUND =================
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("background.jpg")

# ================= FUNCTIONS =================
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def predict_image(img):
    return float(model.predict(preprocess(img), verbose=0)[0][0])

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    preds = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % 15 == 0:
            preds.append(predict_image(frame))
        count += 1

    cap.release()
    return float(np.mean(preds)) if preds else 0.5

# ================= UI =================
st.markdown(
    "<h1 style='text-align:center; color:white;'>Deepfake Detection</h1>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload Image or Video",
    type=["jpg", "png", "jpeg", "mp4", "avi", "mov"]
)

st.markdown("<br>", unsafe_allow_html=True)

# ================= DETECT BUTTON =================
if st.button("Detect", use_container_width=True):

    if uploaded_file is None:
        st.warning("Please upload an image or video.")
    else:
        file_type = uploaded_file.type

        # -------- IMAGE --------
        if "image" in file_type:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            st.image(img, channels="BGR", caption="Uploaded Image")

            pred = predict_image(img)

        # -------- VIDEO --------
        else:
            temp = tempfile.NamedTemporaryFile(delete=False)
            temp.write(uploaded_file.read())
            st.video(temp.name)

            pred = predict_video(temp.name)

        # -------- CONFIDENT DECISION --------
        if pred >= THRESHOLD:
            label = "FAKE"
            color = "red"
            confidence = pred * 100
        else:
            label = "REAL"
            color = "green"
            confidence = (1 - pred) * 100

        st.markdown(
            f"<h2 style='color:{color}; text-align:center;'>Result: {label}</h2>",
            unsafe_allow_html=True
        )

        st.progress(int(confidence))
        st.write(f"Confidence: {confidence:.2f}%")