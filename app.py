import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="AI Eye Analyzer", page_icon="👁️", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mobilenetv2_final.keras"
CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
LABELS = [name.replace("_", " ").title() for name in CLASSES]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def preprocess(image):
    # Preserve the preprocessing used by the deployed model.
    array = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    return np.expand_dims(array, axis=0)

def analyze(image):
    scores = np.asarray(load_model().predict(preprocess(image), verbose=0)[0], dtype=float)
    if scores.shape != (len(CLASSES),) or not np.all(np.isfinite(scores)):
        raise ValueError("Unexpected model output.")
    if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=0.01):
        raise ValueError("Model output is not a normalized class distribution.")
    return scores

def chart_png(title, labels, values):
    from io import BytesIO
    from PIL import ImageDraw, ImageFont

    width, height = 900, 125 + 58 * len(labels)
    canvas = Image.new("RGB", (width, height), "#f6f8fc")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        heading = ImageFont.truetype("DejaVuSans.ttf", 25)
    except OSError:
        font = heading = ImageFont.load_default()
    draw.text((24, 18), title, fill="#14233b", font=heading)
    for i, (label, value) in enumerate(zip(labels, values)):
        y = 70 + 58 * i
        draw.text((24, y + 8), label, fill="#14233b", font=font)
        draw.rounded_rectangle((280, y, 785, y + 35), radius=7, fill="#e1e7f0")
        end = 280 + int(505 * float(np.clip(value, 0, 1)))
        if end > 280:
            draw.rounded_rectangle((280, y, end, y + 35), radius= min(7, max(1, (end - 280) // 2)), fill="#2269ad")
        draw.text((795, y + 8), f"{value:.1%}", fill="#14233b", font=font)
    output = BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()

st.title("👁️ AI Eye Analyzer")
st.caption("Educational fundus-image classification • MobileNetV2")
st.warning("Educational use only. This model is not clinically validated and cannot diagnose or rule out disease. Consult an eye-care professional.")
scan_tab, performance_tab, chat_tab = st.tabs(["Image analysis", "Model performance", "Assistant"])

with scan_tab:
    st.subheader("Upload a fundus image")
    uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.session_state.pop("eye_result", None)
    else:
        image_id = hashlib.sha256(uploaded.getvalue()).hexdigest()
        previous = st.session_state.get("eye_result")
        if previous and previous[0] != image_id:
            st.session_state.pop("eye_result", None)
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", width=420)
            if st.button("Analyze image", type="primary"):
                st.session_state.pop("eye_result", None)
                with st.spinner("Analyzing image..."):
                    scores = analyze(image)
                st.session_state["eye_result"] = (image_id, scores.tolist())
        except Exception:
            st.session_state.pop("eye_result", None)
            st.error("Unable to analyze this image. Check the image and model configuration.")
        current = st.session_state.get("eye_result")
        if current and current[0] == image_id:
            scores = np.array(current[1])
            winner = int(np.argmax(scores))
            st.subheader("Analysis report")
            left, right = st.columns(2)
            left.metric("Highest scoring class", LABELS[winner])
            right.metric("Highest model score", f"{scores[winner]:.1%}")
            st.caption("Scores are model outputs and are not confirmed disease probabilities.")
            chart = pd.DataFrame({"Condition": LABELS, "Model score (%)": scores * 100}).set_index("Condition")
            st.subheader("Scores by condition")
            st.bar_chart(chart)
            st.download_button("Download score chart (PNG)", chart_png("Model scores by condition", LABELS, scores), "eye-scores.png", "image/png")
            for label, score in zip(LABELS, scores):
                st.write(f"{label} — {score:.1%}")
                st.progress(float(np.clip(score, 0, 1)))
            report = {"highest_scoring_class": LABELS[winner], "model_scores": dict(zip(LABELS, scores.tolist())), "notice": "Educational model output only; not a diagnosis."}
            st.download_button("Download report", json.dumps(report, indent=2), "eye-analysis.json", "application/json")

with performance_tab:
    st.subheader("Model performance")
    st.write("Accuracy is measured on a labeled, independent test dataset. It cannot be calculated from one uploaded image.")
    metrics_file = BASE_DIR / "evaluation_metrics.json"
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            values = {key: float(metrics[key]) for key in ["accuracy", "sensitivity", "specificity"] if key in metrics}
            if not values or not metrics.get("dataset") or not all(np.isfinite(v) and 0 <= v <= 1 for v in values.values()):
                raise ValueError("Invalid evaluation metrics")
            st.caption(f"Evaluation dataset: {metrics['dataset']}")
            st.bar_chart(pd.DataFrame({"Metric": list(values), "Score (%)": [v * 100 for v in values.values()]}).set_index("Metric"))
            st.download_button("Download performance chart (PNG)", chart_png("Model performance", [key.title() for key in values], list(values.values())), "eye-performance.png", "image/png")
            st.caption("Sensitivity and specificity are macro averages of one-vs-rest class metrics when generated by evaluate.py.")
            if "sample_count" in metrics:
                st.write(f"Test images: {int(metrics['sample_count'])}")
            if "confusion_matrix" in metrics:
                matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
                if (metrics.get("classes") != CLASSES or matrix.shape != (len(CLASSES), len(CLASSES))
                    or not np.all(np.isfinite(matrix)) or np.any(matrix < 0)
                    or np.any(matrix != np.floor(matrix))):
                    raise ValueError("Invalid confusion matrix")
                st.subheader("Confusion matrix")
                st.caption("Rows are actual labels. Columns are predicted labels. Darker cells contain more images.")
                table = pd.DataFrame(matrix.astype(int), index=LABELS, columns=LABELS)
                maximum = max(float(matrix.max()), 1.0)
                def shade(value):
                    strength = float(value) / maximum
                    return f"background-color: rgba(28, 110, 180, {0.12 + 0.8 * strength:.2f}); color: {'white' if strength > 0.55 else 'black'}"
                st.dataframe(table.style.map(shade), use_container_width=True)
        except (ValueError, KeyError, TypeError, OSError):
            st.error("Evaluation metrics could not be read. Check evaluation_metrics.json.")
    else:
        st.info("No verified test metrics have been provided yet. Add evaluation_metrics.json after evaluating the model on independent labeled data.")

with chat_tab:
    st.subheader("Results assistant")
    st.caption("Local FAQ assistant • Explains the app and its scores. It cannot diagnose or prescribe.")
    if "eye_messages" not in st.session_state:
        st.session_state.eye_messages = []
    for message in st.session_state.eye_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    if question := st.chat_input("Ask about the results or conditions"):
        st.session_state.eye_messages.append({"role": "user", "content": question})
        q = question.lower()
        if any(word in q for word in ["score", "result", "percent", "prediction"]):
            current = st.session_state.get("eye_result")
            if current:
                scores = np.array(current[1])
                i = int(np.argmax(scores))
                answer = f"The latest image has the highest model score for {LABELS[i]} ({scores[i]:.1%}). This is not a confirmed diagnosis. An eye-care professional can assess the image and symptoms."
            else:
                answer = "Upload and analyze an image in the Image analysis tab to see its model scores."
        elif "accuracy" in q or "reliable" in q:
            answer = "Accuracy requires independent labeled test data. Check the Model performance tab for available evaluation metrics."
        elif "cataract" in q:
            answer = "A cataract is clouding of the eye's lens. An eye-care professional can examine the lens and discuss treatment."
        elif "retinopathy" in q or "diabetes" in q:
            answer = "Diabetic retinopathy involves damage to retinal blood vessels associated with diabetes. A dilated eye examination can help assess it."
        elif "glaucoma" in q:
            answer = "Glaucoma damages the optic nerve. Diagnosis usually requires a professional eye examination and additional tests."
        elif "normal" in q:
            answer = "A normal model score cannot rule out eye disease. Seek an eye examination if you have symptoms or concerns."
        else:
            answer = "I can explain model scores, accuracy, cataract, diabetic retinopathy and glaucoma. For personal medical advice, contact an eye-care professional. Sudden vision loss or severe eye pain needs urgent medical attention."
        st.session_state.eye_messages.append({"role": "assistant", "content": answer})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(answer)
