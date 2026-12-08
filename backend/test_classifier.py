import numpy as np
from app.classification.classifier import PoultryClassifier


classifier = PoultryClassifier()

# Dummy 224x224 RGB image
image = np.random.random((224, 224, 3)).astype(np.float32)

result = classifier.predict(image)

print("\n========== CLASSIFICATION RESULT ==========")

print("Predicted class:", result["predicted_class"])
print("Confidence:", round(result["confidence"], 4))
print("Uncertainty:", round(result["uncertainty"], 4))

print("\nAll probabilities:")

for class_name, probability in result["probabilities"].items():
    print(f"{class_name}: {probability:.4f}")

print("===========================================")