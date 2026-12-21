import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿"
)

st.title("🌿 Plant Disease Detection Using CNN")
st.write("Upload a leaf image to detect plant disease.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("Plant_Disease_CNN.keras")

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

uploaded_file = st.file_uploader(
    "Upload Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf", width=300)

    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("Predict Disease"):
        prediction = model.predict(img_array)
        index = np.argmax(prediction[0])
        confidence = float(prediction[0][index]) * 100

        st.success("Prediction: " + str(class_names[index]))
        st.write(f"Confidence: {confidence:.2f}%")