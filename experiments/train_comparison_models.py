import os
import json
import time
import csv
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "data" / "clean_dataset"

OUTPUT_DIR = PROJECT_DIR / "models" / "comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 5

LEARNING_RATE_STAGE1 = 0.001
LEARNING_RATE_STAGE2 = 0.00001

FINE_TUNE_LAYERS = 30

AUTOTUNE = tf.data.AUTOTUNE

tf.keras.utils.set_random_seed(SEED)

print("\n======================================")
print(" POULTRY MODEL COMPARISON TRAINING")
print("======================================")

print("TensorFlow version:", tf.__version__)
print("Dataset:", DATASET_DIR)
print("Output:", OUTPUT_DIR)


# ============================================================
# 2. VERIFY DATASET
# ============================================================

train_dir = DATASET_DIR / "train"
valid_dir = DATASET_DIR / "valid"
test_dir = DATASET_DIR / "test"

for directory in [train_dir, valid_dir, test_dir]:

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}"
        )

class_names = sorted([
    folder.name
    for folder in train_dir.iterdir()
    if folder.is_dir()
])

print("\nClasses:", class_names)

if len(class_names) != 5:
    raise ValueError(
        f"Expected 5 classes, found {len(class_names)}"
    )


# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("\nLoading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=class_names,
    shuffle=True,
    seed=SEED
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    valid_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=class_names,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=class_names,
    shuffle=False
)

train_ds = train_ds.prefetch(AUTOTUNE)
valid_ds = valid_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

class_counts = {}

for index, class_name in enumerate(class_names):

    count = len([
        file
        for file in (train_dir / class_name).iterdir()
        if file.is_file()
    ])

    class_counts[index] = count

labels = []

for class_index, count in class_counts.items():
    labels.extend([class_index] * count)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=np.array(labels)
)

class_weights = {
    index: float(weight)
    for index, weight in enumerate(class_weights_array)
}

print("Class weights:")

for index, weight in class_weights.items():
    print(f"{class_names[index]}: {weight:.4f}")


# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
    ],
    name="data_augmentation"
)


# ============================================================
# 6. MODEL BUILDER
# ============================================================

def build_model(model_name):

    print(f"\nBuilding {model_name}...")

    if model_name == "MobileNetV3Small":

        base_model = tf.keras.applications.MobileNetV3Small(
            input_shape=(224, 224, 3),
            include_top=False,
            weights="imagenet",
            include_preprocessing=True
        )

    elif model_name == "EfficientNetB0":

        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=(224, 224, 3),
            include_top=False,
            weights="imagenet"
        )

    else:
        raise ValueError("Unsupported model")

    # Freeze pretrained layers initially
    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = data_augmentation(inputs)

    # Both selected architectures include their
    # required input preprocessing internally.
    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.30)(x)

    outputs = tf.keras.layers.Dense(
        len(class_names),
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name=model_name
    )

    return model, base_model


# ============================================================
# 7. MODEL TRAINING
# ============================================================

def train_model(model_name):

    print("\n")
    print("=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    model, base_model = build_model(model_name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE_STAGE1
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_stage1 = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            mode="max"
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7
        )
    ]

    # --------------------------------------------------------
    # STAGE 1: TRAIN CLASSIFICATION HEAD
    # --------------------------------------------------------

    print("\nSTAGE 1: Training classification head")

    start_time = time.time()

    history1 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=STAGE1_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks_stage1
    )

    stage1_time = time.time() - start_time

    best_stage1_accuracy = max(
        history1.history["val_accuracy"]
    )

    print(
        "\nBest Stage 1 validation accuracy:",
        round(best_stage1_accuracy * 100, 2),
        "%"
    )

    # --------------------------------------------------------
    # STAGE 2: FINE-TUNING
    # --------------------------------------------------------

    print("\nSTAGE 2: Fine-tuning pretrained layers")

    base_model.trainable = True

    # Freeze all but the last selected layers
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False

    # Keep Batch Normalization layers frozen
    for layer in base_model.layers:
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE_STAGE2
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_stage2 = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            mode="max"
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7
        )
    ]

    start_time = time.time()

    history2 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=STAGE2_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks_stage2
    )

    stage2_time = time.time() - start_time

    best_stage2_accuracy = max(
        history2.history["val_accuracy"]
    )

    print(
        "\nBest Stage 2 validation accuracy:",
        round(best_stage2_accuracy * 100, 2),
        "%"
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = OUTPUT_DIR / f"{model_name}.keras"

    model.save(model_path)

    print("\nModel saved:", model_path)

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating on test dataset...")

    y_true = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    probabilities = model.predict(
        test_ds,
        verbose=1
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_auc = roc_auc_score(
        y_true,
        probabilities,
        multi_class="ovr",
        average="macro"
    )

    weighted_auc = roc_auc_score(
        y_true,
        probabilities,
        multi_class="ovr",
        average="weighted"
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # --------------------------------------------------------
    # INFERENCE LATENCY
    # --------------------------------------------------------

    print("\nMeasuring inference latency...")

    sample_batch, _ = next(iter(test_ds))

    sample_image = sample_batch[0:1]

    # Warm-up
    for _ in range(5):
        _ = model(sample_image, training=False).numpy()

    latency_values = []

    for _ in range(30):

        start = time.perf_counter()

        _ = model(sample_image, training=False).numpy()

        elapsed = time.perf_counter() - start

        latency_values.append(elapsed * 1000)

    average_latency = float(
        np.mean(latency_values)
    )

    # --------------------------------------------------------
    # MODEL SIZE AND PARAMETERS
    # --------------------------------------------------------

    model_size_mb = os.path.getsize(
        model_path
    ) / (1024 * 1024)

    total_parameters = int(
        model.count_params()
    )

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    results = {

        "model": model_name,

        "test_accuracy": float(accuracy),

        "macro_roc_auc": float(macro_auc),

        "weighted_roc_auc": float(weighted_auc),

        "best_stage1_validation_accuracy": float(
            best_stage1_accuracy
        ),

        "best_stage2_validation_accuracy": float(
            best_stage2_accuracy
        ),

        "average_inference_latency_ms": average_latency,

        "model_size_mb": model_size_mb,

        "total_parameters": total_parameters,

        "stage1_training_time_seconds": stage1_time,

        "stage2_training_time_seconds": stage2_time,

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),

        "class_names": class_names
    }

    metadata_path = OUTPUT_DIR / f"{model_name}_results.json"

    with open(metadata_path, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n======================================")
    print(f"RESULTS: {model_name}")
    print("======================================")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro ROC-AUC: {macro_auc:.4f}")
    print(f"Weighted ROC-AUC: {weighted_auc:.4f}")
    print(f"Model Size: {model_size_mb:.2f} MB")
    print(f"Parameters: {total_parameters:,}")
    print(f"Inference Latency: {average_latency:.2f} ms")

    print("\nResults saved:", metadata_path)

    return results


# ============================================================
# 8. TRAIN BOTH MODELS
# ============================================================

all_results = []

for model_name in [
    "MobileNetV3Small",
    "EfficientNetB0"
]:

    result = train_model(model_name)

    all_results.append(result)


# ============================================================
# 9. SAVE COMPARISON CSV
# ============================================================

comparison_path = OUTPUT_DIR / "model_comparison.csv"

fieldnames = [
    "model",
    "test_accuracy",
    "macro_roc_auc",
    "weighted_roc_auc",
    "model_size_mb",
    "total_parameters",
    "average_inference_latency_ms",
    "best_stage1_validation_accuracy",
    "best_stage2_validation_accuracy"
]

with open(
    comparison_path,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for result in all_results:

        writer.writerow({

            key: result[key]

            for key in fieldnames
        })


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n\n")
print("=" * 65)
print(" FINAL MODEL COMPARISON")
print("=" * 65)

for result in all_results:

    print(f"\nModel: {result['model']}")

    print(
        f"Test Accuracy: "
        f"{result['test_accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro ROC-AUC: "
        f"{result['macro_roc_auc']:.4f}"
    )

    print(
        f"Model Size: "
        f"{result['model_size_mb']:.2f} MB"
    )

    print(
        f"Latency: "
        f"{result['average_inference_latency_ms']:.2f} ms"
    )

print("\nComparison CSV:", comparison_path)

print("\nALL TRAINING COMPLETED SUCCESSFULLY.")