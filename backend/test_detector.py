from app.detection.detector import BirdDetector


detector = BirdDetector()

detections = detector.detect("test_birds.jpg")

print("\nDetected birds:")
print("-" * 40)

for bird in detections:
    print(bird)

print("-" * 40)
print(f"Total birds detected: {len(detections)}")
