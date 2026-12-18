
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="AI Eye Analyzer",
    page_icon="👁️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mobilenetv2_final.keras"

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

        st.image(
            image,
            caption="Uploaded Eye Image",
            use_container_width=True
        )

        if st.button("Analyze Image", type="primary"):
            with st.spinner("Analyzing image..."):

                model = load_model()
                prediction = model.predict(
                    preprocess(image),
                    verbose=0
                )[0]

            if len(prediction) != len(CLASSES):
                raise ValueError("Unexpected model output.")

            if not np.all(np.isfinite(prediction)):
                raise ValueError("Invalid model prediction.")

            index = int(np.argmax(prediction))
            result = CLASSES[index]
            confidence = float(prediction[index] * 100)

            scores = {
                name.replace("_", " ").title():
                float(score * 100)
                for name, score in zip(CLASSES, prediction)
            }

            normal_probability = scores["Normal"]
            defect_probability = (
                100 - normal_probability
            )

            st.success("Analysis Completed!")

            st.subheader("AI Prediction")
            st.write(f"**Predicted Class: {result.replace('_', ' ').title()}**")
            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.divider()

            st.subheader("Eye Condition Probability")

            col1, col2 = st.columns(2)

            col1.metric(
                "Possible Defect",
                f"{defect_probability:.2f}%"
            )

            col2.metric(
                "Normal Probability",
                f"{normal_probability:.2f}%"
            )

            st.caption(
                "Possible defect is the combined model probability "
                "of cataract, diabetic retinopathy and glaucoma."
            )

            st.divider()

            st.subheader("Disease Probability Graph")

            chart_data = pd.DataFrame({
                "Probability (%)": scores
            })

            st.bar_chart(
                chart_data,
                horizontal=True,
                x="Probability (%)"
            )

            st.subheader("Detailed Probability Results")

            for name, score in scores.items():
                st.write(f"**{name}: {score:.2f}%**")
                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            st.info(
                "These percentages represent the model's "
                "prediction scores, not confirmed disease "
                "probabilities or medical diagnoses."
            )

    except Exception as error:
        st.error(f"Analysis error: {error}")

st.divider()

st.warning(
    "Educational project only. This model is not a "
    "clinically validated diagnostic tool. It does not "
    "replace examination by a qualified eye-care professional."
)

