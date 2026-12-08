import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\ishas\Desktop\poultry_health_system"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "clean_dataset"
    / "test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "poultry_mobilenetv2.keras"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "Healthy",
    "Bumblefoot",
    "Coryza",
    "CRD",
    "Fowlpox"
]


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# OVERALL ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


print("\n")
print("=" * 60)
print("TEST SET RESULTS")
print("=" * 60)

print(
    f"\nTest Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n")
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print("\nRows = Actual")
print("Columns = Predicted\n")

print(
    f"{'':15s}" +
    "".join(
        f"{name:15s}"
        for name in CLASS_NAMES
    )
)

for i, row in enumerate(cm):

    print(
        f"{CLASS_NAMES[i]:15s}" +
        "".join(
            f"{value:<15d}"
            for value in row
        )
    )


# ============================================================
# PER-CLASS SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("PER-CLASS SUMMARY")
print("=" * 60)

for i, class_name in enumerate(CLASS_NAMES):

    actual_count = np.sum(
        y_true == i
    )

    correct_count = np.sum(
        (y_true == i) &
        (y_pred == i)
    )

    class_accuracy = (
        correct_count / actual_count
        if actual_count > 0
        else 0
    )

    print(
        f"{class_name:12s}: "
        f"{correct_count}/{actual_count} "
        f"correct "
        f"({class_accuracy * 100:.2f}%)"
    )


print("\nEvaluation complete.")