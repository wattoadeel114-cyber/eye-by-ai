# AI Eye Analyzer

An educational Streamlit app using MobileNetV2 to classify fundus images into cataract, diabetic retinopathy, glaucoma or normal. It does not detect skin cancer. The model is not clinically validated and cannot diagnose or rule out disease.

## App features

- Upload a JPG or PNG fundus image and view model scores by class.
- Download a JSON analysis report.
- View evaluation metrics and a confusion-matrix heatmap when evaluation_metrics.json is available.
- Ask the local FAQ assistant about results and the four classes. It uses predefined responses and does not provide medical diagnoses.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Generate the accuracy chart

Use an independent, labeled test dataset with patient-level separation from training and validation. Confirm the class order and preprocessing match the original training pipeline before interpreting results. The app preserves the original repository's class order and 224 x 224 RGB preprocessing.

Arrange test images in these folders:

    test_data/cataract/
    test_data/diabetic_retinopathy/
    test_data/glaucoma/
    test_data/normal/

Run from the repository directory:

    python evaluate.py test_data --dataset "Independent test set version 1"

This creates evaluation_metrics.json beside app.py. Review the results and add that aggregate metrics file to the repository to display the chart. Keep patient images and identifiers out of the public repository. Sensitivity and specificity are macro averages of one-vs-rest class metrics. Evaluation on a test set does not establish clinical validity.

## Streamlit Community Cloud

Deploy app.py from this repository. Changes pushed to the connected branch are picked up by Streamlit. No external chatbot API key is required.
