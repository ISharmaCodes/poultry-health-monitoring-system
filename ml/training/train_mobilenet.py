import os
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\ishas\Desktop\poultry_health_system")

DATASET_DIR = PROJECT_ROOT / "data" / "clean_dataset"

TRAIN_DIR = DATASET_DIR / "train"
VALID_DIR = DATASET_DIR / "valid"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "poultry_mobilenetv2.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 5

EPOCHS_INITIAL = 15
EPOCHS_FINE_TUNE = 10

CLASS_NAMES = [
    "Healthy",
    "Bumblefoot",
    "Coryza",
    "CRD",
    "Fowlpox"
]

SEED = 42


# ============================================================
# CHECK DATASET
# ============================================================

print("\nChecking dataset...")

if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")

if not VALID_DIR.exists():
    raise FileNotFoundError(f"Validation directory not found: {VALID_DIR}")

for class_name in CLASS_NAMES:
    train_class_dir = TRAIN_DIR / class_name
    valid_class_dir = VALID_DIR / class_name

    if not train_class_dir.exists():
        raise FileNotFoundError(
            f"Missing training class folder: {train_class_dir}"
        )

    if not valid_class_dir.exists():
        raise FileNotFoundError(
            f"Missing validation class folder: {valid_class_dir}"
        )

print("Dataset structure looks good.")


# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

print("\nLoading validation dataset...")

valid_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nClass order:")
for index, name in enumerate(CLASS_NAMES):
    print(f"{index}: {name}")


# ============================================================
# PERFORMANCE OPTIMIZATION
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
valid_ds = valid_ds.prefetch(AUTOTUNE)


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

class_counts = []

for class_name in CLASS_NAMES:
    class_dir = TRAIN_DIR / class_name

    count = sum(
        1
        for file in class_dir.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    class_counts.append(count)

class_indices = np.concatenate(
    [
        np.full(count, index)
        for index, count in enumerate(class_counts)
    ]
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=class_indices
)

class_weights = {
    index: float(weight)
    for index, weight in enumerate(weights)
}

print("\nTraining image counts:")

for index, class_name in enumerate(CLASS_NAMES):
    print(
        f"{class_name:12s}: "
        f"{class_counts[index]:4d} images | "
        f"weight = {class_weights[index]:.3f}"
    )


# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip(
            "horizontal"
        ),

        tf.keras.layers.RandomRotation(
            0.08
        ),

        tf.keras.layers.RandomZoom(
            0.10
        ),

        tf.keras.layers.RandomContrast(
            0.10
        )
    ],
    name="data_augmentation"
)


# ============================================================
# BUILD MOBILENETV2
# ============================================================

print("\nLoading ImageNet-pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained feature extractor initially.
base_model.trainable = False


inputs = tf.keras.Input(
    shape=(224, 224, 3),
    name="image"
)

x = data_augmentation(inputs)

# MobileNetV2 preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(
    0.30
)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="predictions"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        mode="max",
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]


# ============================================================
# STAGE 1: TRAIN CLASSIFICATION HEAD
# ============================================================

print("\n")
print("=" * 60)
print("STAGE 1: TRAINING CLASSIFICATION HEAD")
print("=" * 60)

history_initial = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS_INITIAL,
    class_weight=class_weights,
    callbacks=callbacks
)


# ============================================================
# STAGE 2: FINE-TUNE TOP MOBILE NET LAYERS
# ============================================================

print("\n")
print("=" * 60)
print("STAGE 2: FINE-TUNING MOBILENETV2")
print("=" * 60)

base_model.trainable = True

# Freeze earlier layers.
# Fine-tune only the later feature layers.
fine_tune_from = 100

for layer in base_model.layers[:fine_tune_from]:
    layer.trainable = False

# Keep BatchNorm layers frozen for stable fine-tuning.
for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


history_fine = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS_FINE_TUNE,
    class_weight=class_weights,
    callbacks=callbacks
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best saved model...")

best_model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n")
print("=" * 60)
print("FINAL VALIDATION")
print("=" * 60)

validation_loss, validation_accuracy = best_model.evaluate(
    valid_ds,
    verbose=1
)

print(
    f"\nValidation Loss: {validation_loss:.4f}"
)

print(
    f"Validation Accuracy: "
    f"{validation_accuracy * 100:.2f}%"
)


# ============================================================
# SAVE CLASS INFORMATION
# ============================================================

metadata = {
    "model": "MobileNetV2",
    "weights": "ImageNet",
    "image_size": [224, 224],
    "classes": CLASS_NAMES,
    "num_classes": NUM_CLASSES,
    "validation_accuracy": float(validation_accuracy)
}

metadata_path = MODEL_DIR / "poultry_mobilenetv2_metadata.json"

with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


print("\n")
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(f"\nModel saved to:")
print(MODEL_PATH)

print(f"\nMetadata saved to:")
print(metadata_path)