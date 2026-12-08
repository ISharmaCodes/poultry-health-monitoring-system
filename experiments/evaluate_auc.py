import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "poultry_mobilenetv2.keras"
)

TEST_DIR = os.path.join(
    BASE_DIR,
    "data",
    "clean_dataset",
    "test"
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "Healthy",
    "Bumblefoot",
    "Coryza",
    "CRD",
    "Fowlpox"
]

# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")
print()

# --------------------------------------------------
# Load test dataset
# --------------------------------------------------

print("Loading clean test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# --------------------------------------------------
# Collect predictions
# --------------------------------------------------

y_true = []
y_prob = []

print("Running predictions...")

for images, labels in test_dataset:

    probabilities = model.predict(
        images,
        verbose=0
    )

    y_true.extend(
        labels.numpy()
    )

    y_prob.extend(
        probabilities
    )

y_true = np.array(y_true)
y_prob = np.array(y_prob)

y_pred = np.argmax(
    y_prob,
    axis=1
)

# --------------------------------------------------
# Accuracy
# --------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

# --------------------------------------------------
# One-hot labels
# --------------------------------------------------

y_true_one_hot = tf.keras.utils.to_categorical(
    y_true,
    num_classes=len(CLASS_NAMES)
)

# --------------------------------------------------
# ROC-AUC
# --------------------------------------------------

auc_macro = roc_auc_score(
    y_true_one_hot,
    y_prob,
    multi_class="ovr",
    average="macro"
)

auc_weighted = roc_auc_score(
    y_true_one_hot,
    y_prob,
    multi_class="ovr",
    average="weighted"
)

# --------------------------------------------------
# Per-class AUC
# --------------------------------------------------

auc_per_class = {}

for i, class_name in enumerate(CLASS_NAMES):

    auc_per_class[class_name] = roc_auc_score(
        y_true_one_hot[:, i],
        y_prob[:, i]
    )

# --------------------------------------------------
# Results
# --------------------------------------------------

print("=" * 60)
print("POULTRY HEALTH MODEL EVALUATION")
print("=" * 60)

print()
print(f"Test samples: {len(y_true)}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print()
print("ROC-AUC")
print("-" * 60)

print(
    f"Macro ROC-AUC:    {auc_macro:.4f}"
)

print(
    f"Weighted ROC-AUC: {auc_weighted:.4f}"
)

print()
print("Per-Class ROC-AUC")
print("-" * 60)

for class_name, auc in auc_per_class.items():

    print(
        f"{class_name:<15} {auc:.4f}"
    )

# --------------------------------------------------
# Classification report
# --------------------------------------------------

print()
print("Classification Report")
print("-" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )
)

# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

print("Confusion Matrix")
print("-" * 60)

cm = confusion_matrix(
    y_true,
    y_pred
)

print(cm)

print()
print("=" * 60)
print("Evaluation complete.")
print("=" * 60)