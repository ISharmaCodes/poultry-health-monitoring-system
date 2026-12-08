from ultralytics import YOLO


class BirdDetector:
    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect(self, image):
        results = self.model(image)

        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                class_name = result.names[class_id]

                if class_name == "bird":
                    bbox = box.xyxy[0].tolist()

                    detections.append({
                        "class": "bird",
                        "confidence": confidence,
                        "bbox": bbox
                    })

        return detections