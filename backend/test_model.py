import tensorflow as tf
import numpy as np

MODEL_PATH = "../models/avian_disease_model.h5"

CLASSES = [
    "Bumblefoot",
    "Fowlpox",
    "Healthy",
    "Unhealthy",
    "Coryza",
    "CRD"
]

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Create a dummy image using the model's expected input size
height = model.input_shape[1]
width = model.input_shape[2]

dummy_image = np.random.random((1, height, width, 3)).astype(np.float32)

predictions = model.predict(dummy_image, verbose=0)[0]

print("\nPredictions:")
for class_name, probability in zip(CLASSES, predictions):
    print(f"{class_name}: {probability:.4f}")

predicted_index = np.argmax(predictions)

print("\nPredicted class:", CLASSES[predicted_index])
print("Confidence:", f"{predictions[predicted_index]:.4f}")