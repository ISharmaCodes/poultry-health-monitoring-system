import os
import numpy as np
import tensorflow as tf


class PoultryClassifier:

    CLASSES = [
        "Healthy",
        "Bumblefoot",
        "Coryza",
        "CRD",
        "Fowlpox"
    ]

    def __init__(self):
        base_dir = os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(__file__)
                )
            )
        )

        model_path = os.path.join(
            base_dir,
            "models",
            "poultry_mobilenetv2.keras"
        )

        print(f"Loading model from: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at: {model_path}"
            )

        self.model = tf.keras.models.load_model(model_path)

        print("MobileNetV2 poultry health model loaded successfully.")

    def predict(self, image):

        image = np.asarray(image, dtype=np.float32)

        if image.shape != (224, 224, 3):
            raise ValueError(
                f"Expected image shape (224, 224, 3), got {image.shape}"
            )

        image_batch = np.expand_dims(image, axis=0)

        probabilities = self.model.predict(
            image_batch,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(probabilities))

        predicted_class = self.CLASSES[predicted_index]

        confidence = float(probabilities[predicted_index])

        # Normalized entropy as uncertainty
        epsilon = 1e-10

        entropy = -np.sum(
            probabilities * np.log(probabilities + epsilon)
        )

        max_entropy = np.log(len(self.CLASSES))

        uncertainty = float(
            entropy / max_entropy
        )

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "probabilities": {
                class_name: float(probability)
                for class_name, probability
                in zip(self.CLASSES, probabilities)
            }
        }