import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="AI Eye Analyzer",
    page_icon="👁️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_final.keras"

CLASSES = [
    "cataract",
    "diabetic_retinopathy",
    "glaucoma",
    "normal"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

def preprocess(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)

st.title("👁️ AI Eye Analyzer")
st.subheader("Eye Disease Classification")

st.write(
    "Upload an eye fundus image to analyze it "
    "using our trained MobileNetV2 model."
)

uploaded = st.file_uploader(
    "Choose an eye image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image",
                 use_container_width=True)

        if st.button("Analyze Image", type="primary"):
            with st.spinner("Analyzing image..."):
                model = load_model()
                prediction = model.predict(
                    preprocess(image), verbose=0
                )[0]

            if len(prediction) != len(CLASSES):
                raise ValueError("Unexpected model output.")

            index = int(np.argmax(prediction))
            result = CLASSES[index]
            confidence = float(prediction[index] * 100)

            st.success("Analysis completed!")
            st.subheader(result.replace("_", " ").title())
            st.metric("Model Confidence", f"{confidence:.2f}%")

            scores = {
                name.replace("_", " ").title():
                float(score * 100)
                for name, score in zip(CLASSES, prediction)
            }

            st.subheader("Class Probability Scores")
            st.bar_chart(scores)

    except Exception as error:
        st.error(f"Analysis error: {error}")

st.divider()
st.warning(
    "Educational project only. This model is not a "
    "clinically validated diagnostic tool. It does not "
    "replace examination by a qualified eye-care professional."
)
