"""Evaluate the deployed model on an independent labeled image folder.

Usage:
  python evaluate.py path/to/test --dataset "Independent test set, version 1"

The test folder must contain cataract/, diabetic_retinopathy/, glaucoma/,
and normal/ subfolders. Use verified labels and keep patients separate
from training and validation. The output is evaluation_metrics.json.
Metrics are educational estimates and do not establish clinical validity.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).resolve().parent
CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_dir", type=Path)
    parser.add_argument("--dataset", required=True, help="Dataset name and version")
    args = parser.parse_args()
    if not args.dataset.strip():
        parser.error("Dataset description must not be empty")
    files = []
    for index, name in enumerate(CLASSES):
        folder = args.test_dir / name
        if not folder.is_dir():
            parser.error(f"Missing class folder: {folder}")
        images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not images:
            parser.error(f"No test images for {name}")
        files.extend((index, p) for p in images)
    model = tf.keras.models.load_model(BASE / "mobilenetv2_final.keras", compile=False)
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for actual, path in files:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
        scores = np.asarray(model.predict(array[None, ...], verbose=0)[0])
        if scores.shape != (len(CLASSES),) or not np.all(np.isfinite(scores)):
            raise ValueError("Unexpected model output")
        matrix[actual, int(np.argmax(scores))] += 1
    sensitivities, specificities = [], []
    total = int(matrix.sum())
    for i in range(len(CLASSES)):
        tp = int(matrix[i, i])
        fn = int(matrix[i, :].sum()) - tp
        fp = int(matrix[:, i].sum()) - tp
        tn = total - tp - fn - fp
        sensitivities.append(tp / (tp + fn))
        specificities.append(tn / (tn + fp))
    result = {
        "dataset": args.dataset,
        "sample_count": total,
        "model": "mobilenetv2_final.keras",
        "classes": CLASSES,
        "accuracy": float(np.trace(matrix) / total),
        "sensitivity": float(np.mean(sensitivities)),
        "specificity": float(np.mean(specificities)),
        "averaging": "Macro average of one-vs-rest class sensitivity and specificity",
        "confusion_matrix": matrix.tolist(),
        "matrix_rows": "Actual classes in listed order",
        "matrix_columns": "Predicted classes in listed order",
    }
    destination = BASE / "evaluation_metrics.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
